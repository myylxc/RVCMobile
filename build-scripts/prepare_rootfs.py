#!/usr/bin/env python3
"""Clean and finalize the cross-built ARM64 rootfs before creating offline tar.xz bundles.

Must be run after all QEMU tests have exited (refuses to run if qemu-aarch64-static is active).
"""
import argparse
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ENV_REL = "opt/conda/envs/rvc"
NEW_PREFIX = "/opt/conda/envs/rvc"


def qemu_running():
    try:
        out = subprocess.check_output(["pgrep", "-f", "qemu-aarch64-static"], stderr=subprocess.DEVNULL).decode()
        pids = [p for p in out.split() if p and int(p) != os.getpid()]
        return pids
    except Exception:
        return []


def rewrite_text_prefixes(env_dir: Path, old_prefix: str):
    old_b = old_prefix.encode()
    new_b = NEW_PREFIX.encode()
    changed = 0
    for root, dirs, files in os.walk(env_dir):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", "conda-meta")]
        for name in files:
            p = Path(root) / name
            try:
                if p.is_symlink() or p.stat().st_size > 32 * 1024 * 1024:
                    continue
                raw = p.read_bytes()
                if raw.startswith(b"\x7fELF") or b"\x00" in raw[:1024]:
                    continue
                if old_b not in raw:
                    continue
                mode = p.stat().st_mode & 0o777
                p.write_bytes(raw.replace(old_b, new_b))
                p.chmod(mode)
                changed += 1
            except Exception:
                pass
    print(f"[prepare] Rewrote embedded host prefix in {changed} text/config files")


def clean_dir(p: Path):
    if not p.exists():
        return
    for child in p.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default="/home/user/Doubao/chats/38463137893431554")
    ap.add_argument("--old-prefix", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    project = Path(args.project_root).resolve()
    build = project / "build"
    rootfs = build / "rootfs"
    old_prefix = args.old_prefix or str((build / "conda-prefix").resolve())
    if not (rootfs / ENV_REL / "bin/python3.12").is_file():
        sys.exit(f"Conda Python not found in {rootfs}")
    pids = qemu_running()
    if pids and not args.force:
        sys.exit(f"QEMU ARM64 processes still running ({pids}); wait or stop them before cleaning libraries.")

    rvc = rootfs / "opt/rvc/RVC"
    assets = rvc / "assets"
    # Remove staging symlinks; real files are supplied by model bundles 03-06.
    for name in ("hubert_base", "pretrained", "pretrained_v2", "pymss_weights"):
        p = assets / name
        if p.is_symlink():
            p.unlink()
        p.mkdir(parents=True, exist_ok=True)
    ap_file = assets / "astraf0.pt"
    if ap_file.is_symlink() or ap_file.exists():
        ap_file.unlink()
    for name in ("weights", "indices"):
        (assets / name).mkdir(parents=True, exist_ok=True)

    # Runtime helper scripts (latest versions from RVCMobile/runtime)
    scripts_dst = rootfs / "opt/rvc/scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    for fn in ("cover_pipeline.py", "cover_separate_step.py"):
        shutil.copy2(project / "RVCMobile/runtime" / fn, scripts_dst / fn)
        (scripts_dst / fn).chmod(0o755)
    (rvc / "tools/__init__.py").touch(exist_ok=True)

    # Ensure official assets mirror link targets and standard cache/log dirs exist.
    (rootfs / "tmp").mkdir(exist_ok=True)
    (rootfs / "mnt/rvc").mkdir(parents=True, exist_ok=True)

    env_dir = rootfs / ENV_REL
    removed = 0
    for root, dirs, files in os.walk(env_dir, topdown=True):
        for d in list(dirs):
            if d == "__pycache__":
                shutil.rmtree(Path(root) / d, ignore_errors=True)
                dirs.remove(d)
                removed += 1
        for f in files:
            if f.endswith((".pyc", ".pyo")):
                try:
                    (Path(root) / f).unlink()
                    removed += 1
                except Exception:
                    pass
    for extra_pyc in (rvc,):
        for root, dirs, files in os.walk(extra_pyc):
            for d in list(dirs):
                if d == "__pycache__":
                    shutil.rmtree(Path(root) / d, ignore_errors=True)
                    dirs.remove(d)

    # Remove static python archive and bulky docs/manpages (keep Debian copyright files for licensing).
    for static_lib in env_dir.glob("lib/libpython*.a"):
        static_lib.unlink(missing_ok=True)
    clean_dir(rootfs / "usr/share/man")
    for docroot in (rootfs / "usr/share/doc", rootfs / "usr/share/doc-base"):
        if docroot.is_dir() and docroot.name == "doc":
            for pkgdir in list(docroot.iterdir()):
                if not pkgdir.is_dir() or pkgdir.is_symlink():
                    continue
                for child in list(pkgdir.iterdir()):
                    if child.name == "copyright" or child.is_symlink():
                        continue
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        try:
                            child.unlink()
                        except Exception:
                            pass
    # Remove downloaded .deb caches if any exist inside rootfs.
    clean_dir(rootfs / "var/cache/apt/archives")
    print(f"[prepare] Removed {removed} __pycache__/.pyc entries")

    # Rewrite conda cross-prefix in text scripts/configs (standard conda-unpack behavior).
    rewrite_text_prefixes(env_dir, old_prefix)
    # Also rewrite the exact actual path of this env on host, in case micromamba baked it in.
    actual_prefix = str(env_dir)
    if actual_prefix != old_prefix:
        rewrite_text_prefixes(env_dir, actual_prefix)

    # Verify python shebangs no longer point to host build paths.
    bad = []
    for f in (env_dir / "bin").iterdir():
        if f.is_symlink() or not f.is_file():
            continue
        with open(f, "rb") as fh:
            first = fh.readline(4096)
        if first.startswith(b"#!") and str(project).encode() in first:
            bad.append(f.name)
    if bad:
        sys.exit(f"Host shebangs remain in Conda bin: {bad}")
    print("[prepare] Rootfs ready for deterministic tar.xz packaging.")


if __name__ == "__main__":
    main()
