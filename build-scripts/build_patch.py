#!/usr/bin/env python3
"""Generate a tiny incremental script/code patch zip (.zip) importable inside RVC Mobile.

Usage:
  python3 build_patch.py --version 1.0.2 --out patch-v1.0.2.zip \
      opt/rvc/scripts/cover_pipeline.py=/path/to/new/cover_pipeline.py \
      opt/rvc/RVC/infer/pitch.py=/path/to/fixed/pitch.py

Rules:
- Guest target paths may start with opt/rvc/ (RVC code, scripts, and opt/rvc/config/proot_extra.conf)
  or opt/conda/envs/rvc/lib/python3.12/site-packages/ (third-party Python libs, incl. sitecustomize.py),
  and must not contain '..'.
- proot_extra.conf line format: `bind=/host/abs/path:/guest/abs/path` or `env=KEY=VALUE` (# comments ok).
- Each entry is verified in-app by exact size and SHA-256 before atomic replacement; stale .pyc cleared.
- Also supports --from-runtime to package the bundled helper scripts under /opt/rvc/scripts/.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--file", action="append", default=[], help="guest_relative_path=local_file")
    ap.add_argument("--from-runtime", default="", help="RVCMobile project root to pack runtime/*.py into opt/rvc/scripts/")
    args = ap.parse_args()

    def allowed_dst(rel: str) -> bool:
        if ".." in rel or not rel or rel.startswith("/"):
            return False
        return rel.startswith("opt/rvc/") or rel.startswith("opt/conda/envs/rvc/lib/python3.12/site-packages/")

    mapping = []
    if args.from_runtime:
        rt = Path(args.from_runtime).resolve() / "runtime"
        for fn in ("cover_pipeline.py", "cover_separate_step.py", "rvc_cli_threaded.py",
                   "onnx_synth_common.py", "export_onnx_synth.py", "realtime_voice_server.py",
                   "export_hubert_onnx.py", "training_runner.py", "train_official_entry.py", "separate_tool.py", "onnx_sep_tool.py"):
            if (rt / fn).is_file():
                mapping.append((f"opt/rvc/scripts/{fn}", rt / fn))
    for item in args.file:
        if "=" not in item:
            raise SystemExit(f"Bad --file entry (expect dst=src): {item}")
        dst, src = item.split("=", 1)
        mapping.append((dst, Path(src).resolve()))

    files_meta = []
    payloads = []
    for idx, (rel, src) in enumerate(mapping):
        if not allowed_dst(rel) or not src.is_file():
            raise SystemExit(f"Invalid patch mapping: {rel} <- {src}")
        data = src.read_bytes()
        arc = f"files/{idx:04d}"
        files_meta.append({
            "path": rel, "arc": arc,
            "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        })
        payloads.append((arc, data))

    manifest = {"format": 1, "version": args.version, "files": files_meta}
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for arc, data in payloads:
            z.writestr(arc, data)
    print(f"Patch written: {out} ({out.stat().st_size/1024:.1f} KB), {len(files_meta)} files")


if __name__ == "__main__":
    main()
