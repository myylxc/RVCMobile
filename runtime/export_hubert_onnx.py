#!/usr/bin/env python3
"""Export official RVC HuBERT (v1/v2) weights to dynamic-length ONNX with hash caching.

Run inside proot with cwd /opt/rvc/RVC. Only used when the HuBERT ONNX switch is on.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path


def sha256_file(path, chunk=4 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", choices=("v1", "v2"), default="v2")
    ap.add_argument("--hubert-dir", default="assets/hubert_base")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--rvc-root", default="/opt/rvc/RVC")
    args = ap.parse_args()

    os.chdir(args.rvc_root)
    import sys as _sys
    if os.path.abspath(args.rvc_root) not in _sys.path:
        _sys.path.insert(0, os.path.abspath(args.rvc_root))

    out = Path(args.out)
    sidecar = Path(str(out) + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)

    hub_dir = Path(args.hubert_dir)
    weights_bin = hub_dir / "pytorch_model.bin"
    if not weights_bin.is_file():
        raise SystemExit(f"[HuBERT-ONNX] 未找到 HuBERT 权重：{weights_bin.resolve()}")

    t0 = time.time()
    w_sha = sha256_file(weights_bin)
    if not args.force and out.is_file() and sidecar.is_file():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            if meta.get("version") == args.version and meta.get("hubert_sha256") == w_sha:
                print(f"[HuBERT-ONNX] 已有与当前 HuBERT({args.version}) 权重对应的 ONNX，直接复用：{out}", flush=True)
                print(f"HUBERT_ONNX_EXPORT_RESULT={out}", flush=True)
                return 0
        except Exception:
            pass

    import torch
    from torch import nn
    from infer.hubert import load_hubert_model

    print(f"[HuBERT-ONNX] 正在加载官方 HuBERT({args.version}) 权重并导出 ONNX（约 360MB）…", flush=True)
    model = load_hubert_model("cpu", False)
    model.eval()

    class _HubWrap(nn.Module):
        def __init__(self, m, version):
            super().__init__()
            self.m = m
            self.version = version

        def forward(self, input_values):
            o = self.m(input_values=input_values, attention_mask=None,
                       output_hidden_states=True, return_dict=True)
            if self.version == "v2":
                return o.last_hidden_state
            return self.m.final_proj(o.hidden_states[9])

    wrap = _HubWrap(model, args.version).eval()
    tmp_out = Path(str(out) + ".exporting")
    if tmp_out.exists():
        tmp_out.unlink()

    from torch.onnx._internal import onnx_proto_utils
    orig_fn = getattr(onnx_proto_utils, "_add_onnxscript_fn", None)
    if orig_fn is not None:
        onnx_proto_utils._add_onnxscript_fn = lambda proto, custom_opsets: proto
    t_exp = time.time()
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrap,
                (torch.randn(1, 21333, dtype=torch.float32),),
                str(tmp_out),
                input_names=["input_values"],
                output_names=["features"],
                opset_version=17,
                do_constant_folding=True,
                dynamic_axes={"input_values": {1: "samples"}, "features": {1: "frames"}},
            )
    finally:
        if orig_fn is not None:
            onnx_proto_utils._add_onnxscript_fn = orig_fn

    # Self-check against PyTorch on a different input length
    import numpy as np
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(tmp_out), sess_options=so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 32000)).astype(np.float32)
    with torch.no_grad():
        ref = wrap(torch.from_numpy(x)).cpu().numpy()
    got = sess.run(None, {"input_values": x})[0]
    if got.shape != ref.shape:
        raise SystemExit(f"[HuBERT-ONNX] 自检失败：输出形状不一致 {got.shape} vs {ref.shape}")
    max_err = float(np.max(np.abs(got - ref)))
    if max_err > 1e-3:
        raise SystemExit(f"[HuBERT-ONNX] 自检失败：最大误差过大 {max_err}")
    del sess, ref, got, model, wrap

    os.replace(str(tmp_out), str(out))
    meta = {
        "version": args.version,
        "hubert_sha256": w_sha,
        "feat_dim": 256 if args.version == "v1" else 768,
        "exported_at": int(time.time()),
        "size_bytes": out.stat().st_size,
    }
    tmp_meta = Path(str(sidecar) + ".tmp")
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_meta), str(sidecar))
    print(f"[HuBERT-ONNX] 导出与自检完成：{out}（{out.stat().st_size/1024/1024:.1f}MB，最大误差 {max_err:.2e}，导出+自检 {time.time()-t0:.1f}s）", flush=True)
    print(f"HUBERT_ONNX_EXPORT_RESULT={out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
