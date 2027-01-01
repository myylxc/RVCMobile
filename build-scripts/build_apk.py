#!/usr/bin/env python3
"""Build, align and sign full + thin-update APKs without Gradle.

Full APK contains assets/bundles/*.tar.xz; thin-update APK contains code/resources/native libs
plus assets/bundles.json (same bundle hashes so already-extracted stages are recognized).
Both are signed with the SAME persistent release keystore so thin updates overlay full installs.
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# Classic ZIP32 supports 32-bit unsigned offsets/sizes up to 4 GiB. Python defaults ZIP64_LIMIT to
# 2 GiB, which causes Android minizip-based zipalign to reject archives between 2-4 GiB as ZIP64.
zipfile.ZIP64_LIMIT = 0xFFFFFFFF


def run(cmd, env=None):
    print("[apk] " + " ".join(str(x) for x in cmd[:7]) + (" ..." if len(cmd) > 7 else ""), flush=True)
    subprocess.check_call([str(x) for x in cmd], env=env)


def main():
    ap = argparse.ArgumentParser()
    default_project = Path(__file__).resolve().parents[2]
    ap.add_argument("--project-root", default=str(default_project))
    ap.add_argument("--sdk", default="")
    ap.add_argument("--java-home", default=os.environ.get("JAVA_HOME", "/usr/lib/jvm/java-17-openjdk-amd64"))
    ap.add_argument("--only-thin", action="store_true", help="Only build thin update APK")
    ap.add_argument("--bundles-dir", default="", help="Directory containing offline tar.xz bundles (for full APK or --bundles-json)")
    ap.add_argument("--bundles-json", default="", help="Path to bundles.json (defaults to build/apk-assets/bundles.json)")
    ap.add_argument("--keystore", default="", help="Signing keystore path (default: RVCMobile/keystore/rvc-release.keystore, git-ignored)")
    ap.add_argument("--sign-key", default="", help="PKCS#8 private key (.pk8, DER) for direct apksigner signing")
    ap.add_argument("--sign-cert", default="", help="X.509 certificate (.x509.pem) matching --sign-key")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    project = Path(args.project_root).resolve()
    build = project / "build"
    sdk = Path(args.sdk or build / "tools/android-sdk")
    bt = sdk / "build-tools/34.0.0"
    android_jar = sdk / "platforms/android-34/android.jar"
    java_home = Path(args.java_home)
    javac, jar_tool, java_bin, keytool = java_home / "bin/javac", java_home / "bin/jar", java_home / "bin/java", java_home / "bin/keytool"

    assets_dir = build / "apk-assets"
    bundles_json = Path(args.bundles_json) if args.bundles_json else assets_dir / "bundles.json"
    if not bundles_json.is_file():
        fallback = repo / "build-scripts" / "bundles.json"
        if fallback.is_file():
            bundles_json = fallback
    bundles_dir = Path(args.bundles_dir) if args.bundles_dir else assets_dir / "bundles"
    if not bundles_json.is_file():
        sys.exit(f"Missing bundles.json (pass --bundles-json or run make_bundles.py): {bundles_json}")
    if not args.only_thin and not bundles_dir.is_dir():
        sys.exit(f"Missing bundles dir for full APK (pass --bundles-dir or run make_bundles.py): {bundles_dir}")

    w = Path("/tmp/rvc-apk-work")
    if w.exists():
        shutil.rmtree(w)
    for sub in ("classes", "dex", "res"):
        (w / sub).mkdir(parents=True)

    env = os.environ.copy()
    env["JAVA_HOME"] = str(java_home)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(k, None)

    run([bt / "aapt2", "compile", "--dir", repo / "android-app/res", "-o", w / "res/res.zip"], env=env)
    import urllib.request
    java_libs_dir = build / "tools/java-libs"
    java_libs_dir.mkdir(parents=True, exist_ok=True)
    required_jars = [
        "commons-codec-1.16.0.jar", "commons-compress-1.26.2.jar", "commons-io-2.15.1.jar",
        "commons-lang3-3.14.0.jar", "xz-1.9.jar",
    ]
    m2_rel = {
        "commons-codec-1.16.0.jar": "commons-codec/commons-codec/1.16.0",
        "commons-compress-1.26.2.jar": "org/apache/commons/commons-compress/1.26.2",
        "commons-io-2.15.1.jar": "commons-io/commons-io/2.15.1",
        "commons-lang3-3.14.0.jar": "org/apache/commons/commons-lang3/3.14.0",
        "xz-1.9.jar": "org/tukaani/xz/1.9",
    }
    for jn in required_jars:
        jp = java_libs_dir / jn
        if not jp.is_file():
            for base in ("https://maven.aliyun.com/repository/public", "https://repo1.maven.org/maven2"):
                try:
                    urllib.request.urlretrieve(f"{base}/{m2_rel[jn]}/{jn}", jp)
                    break
                except Exception:
                    continue
    r8_jar = build / "tools/r8/r8-8.5.27.jar"
    if not r8_jar.is_file():
        r8_jar.parent.mkdir(parents=True, exist_ok=True)
        for base in ("https://maven.aliyun.com/repository/google", "https://dl.google.com/dl/android/maven2"):
            try:
                urllib.request.urlretrieve(f"{base}/com/android/tools/r8/8.5.27/r8-8.5.27.jar", r8_jar)
                break
            except Exception:
                continue
    if not r8_jar.is_file():
        sys.exit("Missing R8 8.5.27 jar at " + str(r8_jar))
    java_libs = sorted((build / "tools/java-libs").glob("*.jar"))
    needed_libs = list(java_libs)
    cp = str(android_jar) + ":" + ":".join(str(p) for p in java_libs)
    sources = [str(p) for p in sorted((repo / "android-app/src").rglob("*.java"))]
    run([javac, "-encoding", "UTF-8", "-source", "8", "-target", "8", "-cp", cp, "-d", w / "classes"] + sources, env=env)
    app_jar = w / "app-classes.jar"
    run([jar_tool, "cf", app_jar, "-C", w / "classes", "."], env=env)
    run([
        java_bin, "-cp", r8_jar, "com.android.tools.r8.D8",
        "--lib", android_jar, "--min-api", "26", "--output", w / "dex", app_jar, *needed_libs,
    ], env=env)
    dex_file = w / "dex/classes.dex"

    # Build standalone ORT helper DEX jar loaded ONLY via DexClassLoader(librarySearchPath=engineDir).
    # Keeping ai.onnxruntime.* OUT of main classes.dex ensures System.loadLibrary runs with the helper
    # classloader whose native library path is the external engine directory.
    ort_classes_jar = repo / "libs/ort-classes.jar"
    if not ort_classes_jar.is_file():
        ort_classes_jar.parent.mkdir(parents=True, exist_ok=True)
        ort_aar_url = "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android-qnn/1.23.2/onnxruntime-android-qnn-1.23.2.aar"
        ort_aar_tmp = w / "ort-qnn.aar"
        urllib.request.urlretrieve(ort_aar_url, ort_aar_tmp)
        with zipfile.ZipFile(ort_aar_tmp) as za:
            ort_classes_jar.write_bytes(za.read("classes.jar"))
    ort_srcs = [str(p) for p in sorted((repo / "android-app/ort-helper").rglob("*.java"))]
    ort_cls_dir = w / "ort-helper-classes"
    ort_cls_dir.mkdir(parents=True, exist_ok=True)
    run([javac, "-encoding", "UTF-8", "-source", "8", "-target", "8", "-cp", str(android_jar) + ":" + str(ort_classes_jar), "-d", ort_cls_dir] + ort_srcs, env=env)
    ort_helper_code_jar = w / "ort-helper-code.jar"
    run([jar_tool, "cf", ort_helper_code_jar, "-C", ort_cls_dir, "."], env=env)
    ort_dex_dir = w / "ort-dex"
    ort_dex_dir.mkdir(parents=True, exist_ok=True)
    run([
        java_bin, "-cp", r8_jar, "com.android.tools.r8.D8",
        "--lib", android_jar, "--min-api", "26", "--output", ort_dex_dir, ort_helper_code_jar, ort_classes_jar,
    ], env=env)
    ort_helper_asset = w / "ort-helper.jar"
    with zipfile.ZipFile(ort_helper_asset, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as oh:
        oh.write(ort_dex_dir / "classes.dex", "classes.dex")

    # Persistent release keystore (shared by full and all future thin updates)
    ks_dir = repo / "keystore"
    ks_dir.mkdir(parents=True, exist_ok=True)
    use_raw_key = bool(args.sign_key and args.sign_cert)
    keystore = Path(args.keystore) if args.keystore else ks_dir / "rvc-release.keystore"
    keystore.parent.mkdir(parents=True, exist_ok=True)
    import getpass
    store_pass = os.environ.get("RVC_STORE_PASS", "")
    key_pass = os.environ.get("RVC_KEY_PASS", store_pass)
    if not use_raw_key and not store_pass and not keystore.is_file():
        store_pass = key_pass = getpass.getpass("Set password for new local keystore (min 6 chars): ")
        key_pass = key_pass or store_pass
    if not use_raw_key and not store_pass:
        sys.exit("Keystore exists but RVC_STORE_PASS env var is not set. Export RVC_STORE_PASS (and RVC_KEY_PASS) and retry.")
    if not use_raw_key and not keystore.is_file():
        run([
            keytool, "-genkeypair", "-v", "-keystore", keystore, "-storepass", store_pass, "-keypass", key_pass,
            "-alias", "rvc", "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000", "-storetype", "PKCS12",
            "-dname", "CN=RVC Mobile, OU=Offline AI Cover, O=RVCMobile, C=CN",
        ], env=env)

    prebuilt = repo / "prebuilt/arm64-v8a"
    out_dir = project / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [] if args.only_thin else [("full", "1", "1.0.0", "RVC_AI翻唱-v1.0.0-arm64-offline.apk")]
    # Thin update has higher versionCode=2 so PackageManager treats it as an upgrade over the 1.0.0 full APK.
    variants.append(("thin", "16", "1.0.15", "RVC_AI翻唱-v1.0.15-thin-update-arm64.apk"))

    for kind, vc, vn, out_name in variants:
        linked = w / f"linked-{kind}.apk"
        man_tmp = w / f"AndroidManifest-{kind}.xml"
        mtxt = (repo / "android-app/AndroidManifest.xml").read_text(encoding="utf-8")
        import re as _re
        mtxt = _re.sub(r'android:versionCode="\d+"', f'android:versionCode="{vc}"', mtxt)
        mtxt = _re.sub(r'android:versionName="[^"]+"', f'android:versionName="{vn}"', mtxt)
        man_tmp.write_text(mtxt, encoding="utf-8")
        run([
            bt / "aapt2", "link", "-o", linked, "-I", android_jar,
            "--manifest", man_tmp,
            "-R", w / "res/res.zip", "--auto-add-overlay",
            "--version-code", vc, "--version-name", vn,
        ], env=env)
        unsigned = w / f"unsigned-{kind}.apk"
        shutil.copy2(linked, unsigned)
        with zipfile.ZipFile(unsigned, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.write(dex_file, "classes.dex")
            for so in sorted(prebuilt.glob("*.so")):
                zi = zipfile.ZipInfo("lib/arm64-v8a/" + so.name, date_time=(2024, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_STORED
                zi.external_attr = (0o100755 << 16)
                z.writestr(zi, so.read_bytes())
            z.write(bundles_json, "assets/bundles.json")
            z.write(ort_helper_asset, "assets/ort-helper.jar")
            rt_dir = repo / "runtime"
            if rt_dir.is_dir():
                for py in sorted(rt_dir.glob("*.py")):
                    z.write(py, "assets/runtime/" + py.name)
            if kind == "full":
                for bfile in sorted(bundles_dir.glob("*.tar.xz")):
                    zi = zipfile.ZipInfo("assets/bundles/" + bfile.name, date_time=(2024, 1, 1, 0, 0, 0))
                    zi.compress_type = zipfile.ZIP_STORED
                    zi.external_attr = (0o100644 << 16)
                    zi.file_size = bfile.stat().st_size
                    print(f"[apk] Adding {bfile.name} ({bfile.stat().st_size/1e6:.1f} MB) ...", flush=True)
                    with open(bfile, "rb") as src, z.open(zi, "w", force_zip64=False) as dst:
                        shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        aligned = w / f"aligned-{kind}.apk"
        run([bt / "zipalign", "-f", "4", unsigned, aligned], env=env)
        unsigned.unlink(missing_ok=True)
        out_dir = project / "dist"
        out_dir.mkdir(parents=True, exist_ok=True)
        local_final = (w / out_name) if kind == "thin" else (out_dir / out_name)
        local_final.parent.mkdir(parents=True, exist_ok=True)
        if use_raw_key:
            run([
                bt / "apksigner", "sign", "--key", args.sign_key, "--cert", args.sign_cert,
                "--v1-signing-enabled", "true", "--v2-signing-enabled", "true",
                "--out", local_final, aligned,
            ], env=env)
        else:
            run([
                bt / "apksigner", "sign", "--ks", keystore, "--ks-key-alias", "rvc",
                "--ks-pass", "pass:" + store_pass, "--key-pass", "pass:" + key_pass,
                "--v1-signing-enabled", "true", "--v2-signing-enabled", "true",
                "--out", local_final, aligned,
            ], env=env)
        run([bt / "apksigner", "verify", "--verbose", local_final], env=env)
        final_dst = out_dir / out_name
        if local_final != final_dst:
            print(f"[apk] Copying signed {kind} APK to {final_dst} ...", flush=True)
            shutil.copy2(local_final, final_dst)
        local_copy = Path("/tmp") / out_name
        if local_copy != final_dst and kind == "thin":
            shutil.copy2(local_final, local_copy)
        else:
            local_copy = final_dst
        sha = subprocess.check_output(["sha256sum", str(local_final)]).decode().split()[0]
        (final_dst.with_suffix(final_dst.suffix + ".sha256")).write_text(f"{sha}  {final_dst.name}\n")
        print(f"[apk] SUCCESS {kind}: {final_dst} ({final_dst.stat().st_size/1e9:.3f} GB) sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
