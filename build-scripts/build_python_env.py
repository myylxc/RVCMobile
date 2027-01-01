#!/usr/bin/env python3
"""Cross-build the ARM64 Conda Python 3.12 environment on an x86_64 Linux host without running target code.

Steps:
1. micromamba --platform linux-aarch64 create /opt/conda/envs/rvc python=3.12 pip setuptools wheel
2. Build local pure-Python websockets-10.4 wheel (websockets 10.4 has no cp312 binary wheel).
3. Download ARM64 cp312 wheels from domestic mirror (default Aliyun; pass --pypi-index to switch Tsinghua):
   - torch==2.4.1, torchaudio==2.4.1, torchvision==0.19.1 with --no-deps (PyPI ARM64 wheels have no '+cpu')
   - requirements-rest-arm64.txt with --find-links local pure wheels (keeps websockets<11 instead of 17.4)
4. Unpack wheels directly into env site-packages via install_wheels_offline.py (no ARM64 execution).
5. Fix Debian BLAS/LAPACK alternatives symlinks skipped by dpkg-deb -x.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

CONDA_FORGE = "https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge"
PLATFORMS = ["manylinux_2_28_aarch64", "manylinux_2_17_aarch64", "manylinux2014_aarch64", "linux_aarch64"]


def run(cmd, env=None):
    print("[pyenv] " + " ".join(str(x) for x in cmd[:7]) + (" ..." if len(cmd) > 7 else ""), flush=True)
    subprocess.check_call([str(x) for x in cmd], env=env)


def build_websockets_wheel(work: Path, wheels_dir: Path):
    local_wheels = work / "local-wheels"
    out_whl = local_wheels / "websockets-10.4-py3-none-any.whl"
    if out_whl.is_file():
        return local_wheels
    meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/websockets/10.4/json", timeout=60))
    sdist_url = next(u["url"] for u in meta["urls"] if u["packagetype"] == "sdist")
    tgz = work / "websockets-10.4.tar.gz"
    if not tgz.exists():
        with urllib.request.urlopen(sdist_url, timeout=120) as r, open(tgz, "wb") as f:
            shutil.copyfileobj(r, f)
    src_dir = work / "websockets-src"
    if src_dir.exists():
        shutil.rmtree(src_dir)
    src_dir.mkdir()
    with tarfile.open(tgz) as tf:
        tf.extractall(src_dir)
    script = Path(__file__).resolve().parent / "make_pure_wheel.py"
    run([sys.executable, script, src_dir / "websockets-10.4", out_whl])
    return local_wheels


def fix_blas_links(rootfs: Path):
    libdir = rootfs / "usr/lib/aarch64-linux-gnu"
    for sub, soname in (("blas", "libblas.so.3"), ("lapack", "liblapack.so.3")):
        d = libdir / sub
        if not d.is_dir():
            continue
        reals = [p for p in sorted(d.iterdir()) if p.is_file() and not p.is_symlink() and p.name.startswith(soname + ".")]
        inner_link = d / soname
        if reals and not inner_link.exists():
            os.symlink(reals[0].name, inner_link)
        top_link = libdir / soname
        if inner_link.exists():
            if top_link.exists() or top_link.is_symlink():
                top_link.unlink()
            os.symlink(f"{sub}/{soname}", top_link)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default="/home/user/Doubao/chats/38463137893431554")
    ap.add_argument("--pypi-index", default="https://mirrors.aliyun.com/pypi/simple/")
    ap.add_argument("--micromamba", default="")
    args = ap.parse_args()
    project = Path(args.project_root).resolve()
    build = project / "build"
    rootfs = build / "rootfs"
    env_dir = rootfs / "opt/conda/envs/rvc"
    scripts = Path(__file__).resolve().parent
    work = build / "pyenv-build"
    wheels = build / "wheelhouse"
    wheels.mkdir(parents=True, exist_ok=True)

    mamba = Path(args.micromamba) if args.micromamba else build / "downloads/bin/micromamba"
    if not mamba.is_file():
        sys.exit(f"micromamba not found at {mamba}; download from https://micro.mamba.pm/api/micromamba/linux-64/latest")

    if not (env_dir / "bin/python3.12").is_file():
        mamba_root = work / "mamba-root"
        run([
            mamba, "--root-prefix", mamba_root, "create", "-y",
            "--platform", "linux-aarch64", "-c", CONDA_FORGE,
            "--prefix", env_dir, "python=3.12", "pip", "setuptools", "wheel",
        ])
    env = os.environ.copy()
    env.pop("CONDA_PREFIX", None)

    local_wheels = build_websockets_wheel(work, wheels)

    plat_args = []
    for p in PLATFORMS:
        plat_args += ["--platform", p]
    common = [
        sys.executable, "-m", "pip", "download",
        "--only-binary=:all:", "--python-version", "312",
        "--implementation", "cp", "--abi", "cp312", "--abi", "abi3", "--abi", "none",
        *plat_args, "-d", wheels,
        "--index-url", args.pypi_index,
        "--find-links", local_wheels,
    ]
    # Pure python wheels (py3-none-any) are accepted alongside cp312.
    # 1) Core torch stack: --no-deps to avoid x86_64 CUDA dependency markers.
    run(common + ["--no-deps", "torch==2.4.1", "torchaudio==2.4.1", "torchvision==0.19.1"])
    # 2) Everything else from domestic mirror.
    run(common + ["-r", scripts / "requirements-rest-arm64.txt"])

    # Remove any stale non-10.4 websockets wheels (e.g. websockets 17.x pulled before local wheel was used).
    for wh in wheels.glob("websockets-*.whl"):
        if not wh.name.startswith("websockets-10.4-"):
            wh.unlink()

    run([sys.executable, scripts / "install_wheels_offline.py", env_dir, wheels])
    fix_blas_links(rootfs)
    print("[pyenv] Cross Python environment installation complete:", env_dir)


if __name__ == "__main__":
    main()
