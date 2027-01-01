#!/usr/bin/env bash
# Full reproducible build of RVC Mobile (ARM64 APK) on an x86_64 Ubuntu/Debian host.
# Requirements on host: python3, pip, curl, tar, xz, zstd, patchelf, dpkg-deb, dpkg,
#   openjdk-17-jdk, qemu-user-static (only for optional QEMU validation), ca-certificates.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="$(dirname "$ROOT")"
BUILD="$PROJECT/build"
mkdir -p "$BUILD/downloads" "$BUILD/assets-staging" "$BUILD/ubuntu-debs"

# Domestic mirrors (switch TUNA by overriding below env vars if preferred):
PYPI_INDEX="${PYPI_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"
UBUNTU_PORTS_MIRROR="https://mirrors.aliyun.com/ubuntu-ports"
# Uncomment to use Tsinghua PyPI:
# PYPI_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"

# 1. Tools: micromamba, JDK17, Android SDK, R8, Java jars
if [ ! -x "$BUILD/downloads/bin/micromamba" ]; then
  curl -fL "https://micro.mamba.pm/api/micromamba/linux-64/latest" -o "$BUILD/downloads/micromamba.tar.bz2"
  tar -xjf "$BUILD/downloads/micromamba.tar.bz2" -C "$BUILD/downloads" bin/micromamba
fi
bash "$ROOT/build-scripts/fetch_android_build_tools.sh" "$PROJECT"

MIRROR_UBASE="https://mirrors.ustc.edu.cn/ubuntu-cdimage/ubuntu-base/releases/24.04/release/ubuntu-base-24.04.5-base-arm64.tar.gz"
UBASE_TGZ="$BUILD/downloads/ubuntu-base-24.04.5-base-arm64.tar.gz"
if [ ! -f "$UBASE_TGZ" ]; then curl -fL "$MIRROR_UBASE" -o "$UBASE_TGZ"; fi
if [ ! -f "$BUILD/rootfs/usr/bin/bash" ]; then
  mkdir -p "$BUILD/rootfs"
  tar -xzf "$UBASE_TGZ" -C "$BUILD/rootfs" --no-same-owner --exclude='./dev/*'
fi

# 2. ffmpeg + audio libraries from Ubuntu-ports ARM64 debs (Aliyun domestic mirror) and BLAS links
if [ ! -x "$BUILD/rootfs/usr/bin/ffmpeg" ]; then
  python3 "$ROOT/build-scripts/fetch_ubuntu_arm64_debs.py" "$BUILD/rootfs" "$BUILD/ubuntu-debs" \
    ffmpeg libsndfile1 libportaudio2 libblas3 liblapack3
fi

# 3. Official RVC source (pinned commit; re-clone if missing)
if [ ! -f "$BUILD/rootfs/opt/rvc/RVC/webui.py" ]; then
  if [ ! -d "$BUILD/src/rvc-upstream/.git" ]; then
    git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git "$BUILD/src/rvc-upstream"
  fi
  git -C "$BUILD/src/rvc-upstream" checkout 18fe9fc8e820b9845cdfdb3b20409f5f4b17113c
  mkdir -p "$BUILD/rootfs/opt/rvc"
  rm -rf "$BUILD/rootfs/opt/rvc/RVC"
  cp -a "$BUILD/src/rvc-upstream" "$BUILD/rootfs/opt/rvc/RVC"
  touch "$BUILD/rootfs/opt/rvc/RVC/tools/__init__.py"
  mkdir -p "$BUILD/rootfs/opt/rvc/RVC/logs"
  if [ -d "$BUILD/rvc-src-assets/mute" ]; then
    cp -a "$BUILD/rvc-src-assets/mute" "$BUILD/rootfs/opt/rvc/RVC/logs/mute"
  fi
fi

# 4. Cross Conda Python 3.12 + offline ARM64 wheels + BLAS links
python3 "$ROOT/build-scripts/build_python_env.py" --project-root "$PROJECT" --pypi-index "$PYPI_INDEX"

# 5. Official RVC models + hubert + AstraF0 + separator (LFS SHA256 verified) and Termux proot native
python3 "$ROOT/build-scripts/download_official_assets.py" "$BUILD/assets-staging"
python3 "$ROOT/build-scripts/fetch_proot_native.py" "$PROJECT"

# 6. Clean rootfs (refuses while QEMU tests are running), build 6 tar.xz bundles, build & sign APK
python3 "$ROOT/build-scripts/prepare_rootfs.py" --project-root "$PROJECT"
python3 "$ROOT/build-scripts/make_bundles.py" --project-root "$PROJECT"
python3 "$ROOT/build-scripts/build_apk.py" --project-root "$PROJECT"
