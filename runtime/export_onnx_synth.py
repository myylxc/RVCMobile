#!/usr/bin/env python3
"""Proot CLI entry to convert an RVC .pth voice model into a dynamic-length ONNX synthesizer."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/rvc/scripts")
from onnx_synth_common import export_pth_to_onnx  # noqa: E402


def _sha256(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def ensure_onnx(pth_path, out_path, force=False):
    pth = Path(pth_path)
    if not pth.is_file():
        raise FileNotFoundError(f"音色模型不存在：{pth}")
    out = Path(out_path)
    meta_p = Path(str(out) + ".json")
    if out.is_file() and meta_p.is_file() and not force:
        try:
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            if m.get("imported_external"):
                print(f"[ONNX转换] 检测到外部导入的 ONNX 模型（imported_external 标记），直接复用不重导：{out}", flush=True)
                return str(out.resolve())
            if m.get("pth_size") == pth.stat().st_size and m.get("pth_sha256") == _sha256(pth):
                print(f"[ONNX转换] 已有与当前 .pth 完全对应的 ONNX 模型，直接复用：{out}", flush=True)
                return str(out.resolve())
        except Exception:
            pass
    return export_pth_to_onnx(pth, out, rvc_root="/opt/rvc/RVC", log=lambda m: print(m, flush=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    pth = Path(args.pth)
    if not pth.is_file() and not pth.is_absolute():
        cand = Path("/opt/rvc/RVC/assets/weights") / args.pth
        if cand.is_file():
            pth = cand
    out = ensure_onnx(pth, args.out, force=args.force)
    print("ONNX_EXPORT_RESULT=" + out, flush=True)


if __name__ == "__main__":
    main()
