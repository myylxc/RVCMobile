#!/usr/bin/env bash
# Download Android SDK cmdline-tools, platform 34, build-tools 34.0.0, R8 8.5.27 and Apache Java jars.
set -euo pipefail
PROJECT="$1"
BUILD="$PROJECT/build"
TOOLS="$BUILD/tools"
SDK="$TOOLS/android-sdk"
mkdir -p "$TOOLS/java-libs" "$TOOLS/r8" "$BUILD/downloads"

# Note: clear empty proxy env vars which break Java's URL parser in some CI environments.
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy || true

JAVA_HOME_DEFAULT="/usr/lib/jvm/java-17-openjdk-amd64"
if [ ! -x "$JAVA_HOME_DEFAULT/bin/javac" ]; then
  echo "OpenJDK 17 is required (expected at $JAVA_HOME_DEFAULT). Please install openjdk-17-jdk." >&2
  exit 1
fi

if [ ! -x "$SDK/cmdline-tools/latest/bin/sdkmanager" ]; then
  mkdir -p "$SDK/cmdline-tools"
  CT_ZIP="$BUILD/downloads/commandlinetools-linux-11076708_latest.zip"
  curl -fL "https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip" -o "$CT_ZIP"
  rm -rf "$SDK/cmdline-tools/unpack"
  mkdir -p "$SDK/cmdline-tools/unpack"
  python3 -m zipfile -e "$CT_ZIP" "$SDK/cmdline-tools/unpack"
  rm -rf "$SDK/cmdline-tools/latest"
  mv "$SDK/cmdline-tools/unpack/cmdline-tools" "$SDK/cmdline-tools/latest"
  rm -rf "$SDK/cmdline-tools/unpack"
fi

export JAVA_HOME="$JAVA_HOME_DEFAULT"
yes | "$SDK/cmdline-tools/latest/bin/sdkmanager" --licenses >/dev/null 2>&1 || true
"$SDK/cmdline-tools/latest/bin/sdkmanager" "platform-tools" "platforms;android-34" "build-tools;34.0.0"

for coord in \
  "org/apache/commons/commons-compress/1.26.2/commons-compress-1.26.2.jar" \
  "commons-io/commons-io/2.15.1/commons-io-2.15.1.jar" \
  "org/tukaani/xz/1.9/xz-1.9.jar"; do
  fname="$(basename "$coord")"
  if [ ! -s "$TOOLS/java-libs/$fname" ]; then
    curl -fL "https://maven.aliyun.com/repository/central/$coord" -o "$TOOLS/java-libs/$fname"
  fi
done

if [ ! -s "$TOOLS/r8/r8-8.5.27.jar" ]; then
  curl -fL "https://maven.aliyun.com/repository/google/com/android/tools/r8/8.5.27/r8-8.5.27.jar" -o "$TOOLS/r8/r8-8.5.27.jar"
fi
echo "Android build tools ready in $SDK"
