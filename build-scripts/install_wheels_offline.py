#!/usr/bin/env python3
"""Install downloaded wheel files directly into a cross-architecture Conda prefix without executing target code."""
import configparser
import hashlib
import os
import shutil
import stat
import sys
import zipfile
from pathlib import Path

CANON_PYTHON = "/opt/conda/envs/rvc/bin/python"


def fix_shebang(data: bytes) -> bytes:
    if not data.startswith(b"#!"):
        return data
    nl = data.find(b"\n")
    if nl < 0:
        nl = len(data)
    first = data[2:nl].decode("utf-8", "ignore")
    if "python" in first:
        return b"#!" + CANON_PYTHON.encode() + data[nl:]
    return data


def install_wheel(whl: Path, prefix: Path):
    site = prefix / "lib/python3.12/site-packages"
    site.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(whl) as z:
        names = z.namelist()
        wheel_file = next(n for n in names if n.endswith(".dist-info/WHEEL"))
        dist_info_dir = wheel_file.rsplit("/", 1)[0]
        data_dir = dist_info_dir[:-len(".dist-info")] + ".data"
        ep_name = dist_info_dir + "/entry_points.txt"
        eps = z.read(ep_name).decode("utf-8", "replace") if ep_name in names else None
        for info in z.infolist():
            arc = info.filename
            if arc.endswith("/") or arc.startswith("__MACOSX/"):
                continue
            target_rel = None
            mode = 0o644
            if arc.startswith(data_dir + "/"):
                rest = arc[len(data_dir) + 1:]
                kind, _, sub = rest.partition("/")
                if not sub:
                    continue
                if kind == "scripts":
                    target = prefix / "bin" / sub
                    target.parent.mkdir(parents=True, exist_ok=True)
                    data = fix_shebang(z.read(arc))
                    target.write_bytes(data)
                    target.chmod(0o755)
                    continue
                elif kind == "data":
                    target = prefix / sub
                elif kind in ("purelib", "platlib"):
                    target = site / sub
                elif kind == "include":
                    target = prefix / "include" / sub
                else:
                    target = prefix / sub
            else:
                target = site / arc
            target.parent.mkdir(parents=True, exist_ok=True)
            raw = z.read(arc)
            # Symlink support in wheels via external_attr
            ftype = (info.external_attr >> 16) & 0o170000
            if ftype == stat.S_IFLNK:
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(raw.decode("utf-8"))
                continue
            # Replace directories accidentally overwritten as files, or old files
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            target.write_bytes(raw)
            if ftype or (info.external_attr >> 16) & 0o111 or arc.endswith((".so",)) or ".so." in arc:
                target.chmod(0o755)
            else:
                target.chmod(0o644)

        if eps:
            parser = configparser.ConfigParser()
            parser.read_string(eps)
            if parser.has_section("console_scripts"):
                for name, val in parser.items("console_scripts"):
                    mod, _, func = val.partition(":")
                    func = func.strip() or "main"
                    script = (
                        f"#!{CANON_PYTHON}\n"
                        "import sys\n"
                        f"from {mod} import {func} as _entry\n"
                        "if __name__ == '__main__':\n"
                        "    sys.exit(_entry())\n"
                    )
                    out = prefix / "bin" / name.strip()
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(script)
                    out.chmod(0o755)


def main():
    prefix = Path(sys.argv[1]).resolve()
    wheel_dir = Path(sys.argv[2]).resolve()
    wheels = sorted(wheel_dir.glob("*.whl"))
    if not wheels:
        raise SystemExit("No wheels found in " + str(wheel_dir))
    for i, w in enumerate(wheels, 1):
        install_wheel(w, prefix)
        if i % 20 == 0 or i == len(wheels):
            print(f"Installed {i}/{len(wheels)} wheels", flush=True)
    # Ensure pip/setuptools scripts and python shebangs point inside guest rootfs.
    for p in (prefix / "bin").iterdir():
        if p.is_file() and not p.is_symlink():
            head = p.open("rb").read(128)
            if head.startswith(b"#!") and b"python" in head.split(b"\n", 1)[0]:
                p.write_bytes(fix_shebang(p.read_bytes()))
                p.chmod(0o755)


if __name__ == "__main__":
    main()
