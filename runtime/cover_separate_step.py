#!/usr/bin/env python3
"""One separation subprocess for AI cover. Runs official RVC PyMSS wrapper and exits to release RAM."""
import argparse
import json
import os
import sys
from pathlib import Path

RVC_ROOT = Path("/opt/rvc/RVC")
if str(RVC_ROOT) not in sys.path:
    sys.path.insert(0, str(RVC_ROOT))
os.chdir(RVC_ROOT)
os.environ.setdefault("weight_pymss_root", str(RVC_ROOT / "assets/pymss_weights"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--model-id", default="vocals-bs-roformer-368")
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("RVC_CPU_THREADS", "6")))
    args = parser.parse_args()
    th = max(1, min(64, args.threads))
    for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(th)
    import torch
    torch.set_num_threads(th)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    print(f"[分离] PyTorch 线程数：{torch.get_num_threads()}", flush=True)

    import sys as _sys, importlib as _importlib
    _argv_bak = _sys.argv
    try:
        _sys.argv = [_argv_bak[0] if _argv_bak else "cover_separate_step.py"]
        _pw = _importlib.import_module("tools.pymss_webui")
    finally:
        _sys.argv = _argv_bak
    MODEL_BY_ID, MSSTBatchSeparator = _pw.MODEL_BY_ID, _pw.MSSTBatchSeparator

    spec = MODEL_BY_ID[args.model_id]
    work = Path(args.work_dir)
    vocal_dir = work / "vocals"
    accomp_dir = work / "accompaniment"
    vocal_dir.mkdir(parents=True, exist_ok=True)
    accomp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[分离] 使用模型：{spec.label} ({spec.model_id})", flush=True)
    with MSSTBatchSeparator(spec, "wav", str(vocal_dir), str(accomp_dir)) as batch:
        result = batch.separate_file(args.input)
    outputs = result.get("outputs", [])
    if len(outputs) < 2:
        raise RuntimeError("分离结果不完整：" + repr(result))
    payload = {
        "vocal": outputs[0],
        "accompaniment": outputs[1],
        "inference_seconds": result.get("inference_seconds"),
    }
    Path(args.result_json).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("[分离] 完成：" + json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
