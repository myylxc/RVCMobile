#!/usr/bin/env python3
"""Download official Termux proot + loader (64/32) + libs for Android ARM64 and place them in prebuilt/.

PackageManager extracts ONLY lib/<abi>/lib*.so files, so:
- Termux proot binary is named libproot.so (PT_INTERP /system/bin/linker64 stays untouched).
- 64-bit loader is libproot_loader.so, 32-bit loader is libproot_loader32.so (both static).
- libtalloc.so.2 -> libtalloc2.so (SONAME and DT_NEEDED patched via patchelf; RUNPATH $ORIGIN).
"""
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

TERMUX_BASE = "https://packages.termux.dev/apt/termux-main"


def fetch(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)


def parse_packages(txt: str):
    out = {}
    for stanza in txt.split("\n\n"):
        d = {}
        for line in stanza.splitlines():
            if line and not line.startswith(" ") and ": " in line:
                k, v = line.split(": ", 1)
                d[k] = v
        if d.get("Package") in ("proot", "libtalloc", "libandroid-shmem"):
            out[d["Package"]] = d
    return out


def main():
    project = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    work = project / "build" / "termux-native"
    work.mkdir(parents=True, exist_ok=True)
    idx = work / "Packages"
    fetch(f"{TERMUX_BASE}/dists/stable/main/binary-aarch64/Packages", idx)
    pkgs = parse_packages(idx.read_text(encoding="utf-8", errors="replace"))
    extract_root = work / "extract"
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir()
    for name in ("proot", "libtalloc", "libandroid-shmem"):
        deb = work / Path(pkgs[name]["Filename"]).name
        fetch(f"{TERMUX_BASE}/{pkgs[name]['Filename']}", deb)
        subprocess.check_call(["dpkg-deb", "-x", str(deb), str(extract_root)])

    files = [p for p in extract_root.rglob("*") if p.is_file() and not p.is_symlink()]

    def find_elf(pred):
        for p in files:
            data = p.read_bytes()[:20]
            if len(data) >= 20 and data[:4] == b"\x7fELF" and data[4] in (1, 2) and pred(p, data):
                return p
        return None

    proot_bin = find_elf(lambda p, d: p.name == "proot" and "/bin/" in str(p))
    loader64 = find_elf(lambda p, d: "loader" in p.name and d[4] == 2)
    loader32 = find_elf(lambda p, d: "loader" in p.name and d[4] == 1)
    talloc = next((p for p in files if p.name.startswith("libtalloc.so.2")), None)
    shmem = next((p for p in files if p.name.startswith("libandroid-shmem.so")), None)
    for label, item in (("proot", proot_bin), ("loader64", loader64), ("loader32", loader32), ("libtalloc", talloc), ("shmem", shmem)):
        if item is None:
            sys.exit(f"Could not find {label} in Termux packages")

    out = project / "RVCMobile/prebuilt/arm64-v8a"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(proot_bin, out / "libproot.so")
    shutil.copy2(loader64, out / "libproot_loader.so")
    shutil.copy2(loader32, out / "libproot_loader32.so")
    shutil.copy2(talloc, out / "libtalloc2.so")
    shutil.copy2(shmem, out / "libandroid-shmem.so")

    # Patch SONAME of talloc and NEEDED entry of proot; preserve /system/bin/linker64 interpreter.
    subprocess.check_call(["patchelf", "--set-soname", "libtalloc2.so", str(out / "libtalloc2.so")])
    subprocess.check_call(["patchelf", "--replace-needed", "libtalloc.so.2", "libtalloc2.so",
                           "--set-rpath", "$ORIGIN", str(out / "libproot.so")])
    for f in out.glob("*.so"):
        f.chmod(0o755)
    print("Native proot + loaders installed to", out)


if __name__ == "__main__":
    main()
