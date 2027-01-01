#!/usr/bin/env python3
"""Build a py3-none-any wheel for pure-Python packages lacking a cp312 wheel (e.g. websockets 10.4)."""
import base64
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path


def urlsafe_b64(data):
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def build(src_root: Path, out_wheel: Path):
    src_root = src_root.resolve()
    pkg_dir = src_root / "src" / "websockets"
    version = "10.4"
    dist_info = f"websockets-{version}.dist-info"
    metadata_txt = (src_root / "PKG-INFO").read_text(encoding="utf-8")
    files = {}
    for p in sorted(pkg_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            arc = "websockets/" + p.relative_to(pkg_dir).as_posix()
            files[arc] = p.read_bytes()
    files[f"{dist_info}/METADATA"] = (metadata_txt + "\n").encode("utf-8")
    files[f"{dist_info}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: rvc-mobile-offline-builder\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    files[f"{dist_info}/top_level.txt"] = b"websockets\n"
    record_rows = []
    for arc, data in files.items():
        digest = "sha256=" + urlsafe_b64(hashlib.sha256(data).digest())
        record_rows.append((arc, digest, str(len(data))))
    record_name = f"{dist_info}/RECORD"
    record_rows.append((record_name, "", ""))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerows(record_rows)
    files[record_name] = buf.getvalue().encode("utf-8")
    out_wheel.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_wheel, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, data in files.items():
            z.writestr(arc, data)
    print("Built", out_wheel)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
