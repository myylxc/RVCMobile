#!/usr/bin/env python3
"""Build the 6 deterministic, independently resumable tar.xz bundles embedded in the APK.

Uses hardlinks into staging trees (zero copy of GBs of weights) and GNU tar piped to xz.
Outputs bundles plus assets/bundles.json into <build>/apk-assets/.
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path


def link_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.link(src, dst)


def link_tree(src: Path, dst: Path, exclude=None):
    dst.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(dst, stat.S_IMODE(src.stat().st_mode))
    except Exception:
        pass
    for entry in sorted(os.scandir(src), key=lambda e: e.name):
        if exclude and exclude(entry.path, entry.name):
            continue
        s = Path(entry.path)
        d = dst / entry.name
        if entry.is_symlink():
            if d.exists() or d.is_symlink():
                if d.is_dir() and not d.is_symlink():
                    shutil.rmtree(d)
                else:
                    d.unlink()
            os.symlink(os.readlink(s), d)
        elif entry.is_dir():
            if d.is_symlink() or (d.exists() and not d.is_dir()):
                d.unlink()
            link_tree(s, d, exclude)
        elif entry.is_file():
            if d.exists() or d.is_symlink():
                if d.is_dir() and not d.is_symlink():
                    shutil.rmtree(d)
                else:
                    d.unlink()
            os.link(s, d)


def dir_size(stage: Path):
    total = 0
    for root, dirs, files in os.walk(stage):
        for f in files:
            p = Path(root) / f
            if not p.is_symlink() and p.is_file():
                total += p.stat().st_size
    return total


def pack_system_tar_xz(rootfs: Path, out_file: Path):
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.parent / (out_file.name + ".partial")
    if tmp.exists():
        tmp.unlink()
    members = []
    for e in sorted(os.scandir(rootfs), key=lambda x: x.name):
        if e.name in ("opt", "dev", "proc", "sys", "run"):
            continue
        members.append("./" + e.name)
    members.append("./opt/conda")
    tar_cmd = [
        "tar", "-C", str(rootfs),
        "--exclude=./opt/conda/pkgs", "--exclude=*/__pycache__", "--exclude=*.pyc",
        "--exclude=*/include", "--exclude=./opt/conda/envs/rvc/include", "--exclude=./usr/include",
        "--exclude=*/cmake", "--exclude=./tmp/*", "--exclude=./mnt/*",
        "--exclude=*.a", "--exclude=./usr/share/doc/*/changelog*",
        "--format=gnu", "--numeric-owner", "--owner=0", "--group=0",
        "--mode=u+rwX,go+rX", "-cf", "-",
    ] + members
    with open(tmp, "wb") as out:
        t = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
        x = subprocess.Popen(["xz", "-1", "-T2"], stdin=t.stdout, stdout=out)
        t.stdout.close()
        xrc = x.wait()
        trc = t.wait()
        if trc != 0 or xrc != 0:
            raise RuntimeError(f"system tar/xz failed: tar={trc}, xz={xrc}")
    tmp.rename(out_file)


def pack_tar_xz(stage: Path, out_file: Path):
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.parent / (out_file.name + ".partial")
    if tmp.exists():
        tmp.unlink()
    # Fixed mtime/ownership/order for byte-reproducible archives; xz -1 keeps memory small on CI.
    tar_cmd = [
        "tar", "-C", str(stage),
        "--format=gnu", "--numeric-owner", "--owner=0", "--group=0",
        "--sort=name", "--mtime=@1704067200", "--mode=u+rwX,go+rX",
        "-cf", "-", ".",
    ]
    with open(tmp, "wb") as out:
        t = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
        x = subprocess.Popen(["xz", "-1", "-T2"], stdin=t.stdout, stdout=out)
        t.stdout.close()
        xrc = x.wait()
        trc = t.wait()
        if trc != 0 or xrc != 0:
            raise RuntimeError(f"tar/xz failed for {out_file.name}: tar={trc}, xz={xrc}")
    tmp.rename(out_file)


def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default="/home/user/Doubao/chats/38463137893431554")
    ap.add_argument("--only", default="", help="Comma-separated bundle ids to build now (others merged from prior manifest)")
    args = ap.parse_args()
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    project = Path(args.project_root).resolve()
    build = project / "build"
    rootfs = build / "rootfs"
    src_assets = build / "rvc-src-assets"
    bundles_out = build / "bundles"
    stage_root = build / "bundle-staging"
    assets_out = build / "apk-assets"

    stage_root.mkdir(parents=True, exist_ok=True)
    bundles_out.mkdir(parents=True, exist_ok=True)
    (assets_out / "bundles").mkdir(parents=True, exist_ok=True)

    specs = []

    # 01 System rootfs + Conda env: streamed directly from rootfs (no slow network-FS hardlink staging).
    # C/C++ header dirs under include/ and conda cmake files are compile-time only and excluded.
    if not only or "system" in only:
        specs.append(("system", "01-system-rootfs.tar.xz", "Ubuntu 24.04 ARM64 + Conda PyTorch 环境 + ffmpeg",
                      "opt/conda/envs/rvc/bin/python3.12", rootfs))

    # 02 Clean official RVC source + runtime scripts, no big models
    if not only or "rvc-app" in only:
        s2 = stage_root / "rvc-app"
        skip_dirs_names = {".git", "__pycache__"}
        asset_exclude_names = {"hubert_base", "pretrained", "pretrained_v2", "pymss_weights"}

        def rvc_exclude(p, name):
            if name in skip_dirs_names or name.endswith((".pyc", ".part")):
                return True
            if name in asset_exclude_names and Path(p).parent.name == "assets":
                return True
            if name == "astraf0.pt" and Path(p).parent.name == "assets":
                return True
            if name in ("weights", "indices") and Path(p).parent.name == "assets":
                return True
            return False

        link_tree(rootfs / "opt/rvc", s2 / "opt/rvc", exclude=rvc_exclude)
        scripts_stage = s2 / "opt/rvc/scripts"
        scripts_stage.mkdir(parents=True, exist_ok=True)
        for fn in ("cover_pipeline.py", "cover_separate_step.py", "rvc_cli_threaded.py"):
            link_file(project / "RVCMobile/runtime" / fn, scripts_stage / fn)
        for rel in ("assets/hubert_base", "assets/pretrained", "assets/pretrained_v2",
                    "assets/pymss_weights", "assets/weights", "assets/indices"):
            (s2 / "opt/rvc/RVC" / rel).mkdir(parents=True, exist_ok=True)
        specs.append(("rvc-app", "02-rvc-app.tar.xz", "官方 RVC WebUI 源码 + 一键翻唱脚本",
                      "opt/rvc/RVC/webui.py", s2))

    # 03 HuBERT + AstraF0 pitch model
    if not only or "hubert" in only:
        s3 = stage_root / "hubert"
        link_tree(src_assets / "hubert_base", s3 / "opt/rvc/RVC/assets/hubert_base")
        link_file(src_assets / "astraf0.pt", s3 / "opt/rvc/RVC/assets/astraf0.pt")
        specs.append(("hubert", "03-model-hubert.tar.xz", "官方 HuBERT-base 特征提取 + AstraF0 音高底模",
                      "opt/rvc/RVC/assets/hubert_base/pytorch_model.bin", s3))

    # 04 V1 pretrained generator/discriminator sets (F0 + non-F0, 32k/40k/48k)
    if not only or "pretrained-v1" in only:
        s4 = stage_root / "pretrained-v1"
        for fn in sorted(os.listdir(src_assets / "pretrained")):
            if fn.endswith(".pth"):
                link_file(src_assets / "pretrained" / fn, s4 / "opt/rvc/RVC/assets/pretrained" / fn)
        specs.append(("pretrained-v1", "04-model-pretrained-v1.tar.xz", "官方 RVC v1 预训练底模全集（F0+非F0，32k/40k/48k）",
                      "opt/rvc/RVC/assets/pretrained/f0G40k.pth", s4))

    # 05 V2 pretrained generator/discriminator sets (F0 + non-F0, 32k/40k/48k)
    if not only or "pretrained-v2" in only:
        s5 = stage_root / "pretrained-v2"
        for fn in sorted(os.listdir(src_assets / "pretrained_v2")):
            if fn.endswith(".pth"):
                link_file(src_assets / "pretrained_v2" / fn, s5 / "opt/rvc/RVC/assets/pretrained_v2" / fn)
        specs.append(("pretrained-v2", "05-model-pretrained-v2.tar.xz", "官方 RVC v2 预训练底模全集（F0+非F0，32k/40k/48k）",
                      "opt/rvc/RVC/assets/pretrained_v2/f0G40k.pth", s5))

    # 06 PyMSS vocal separation (vocals-bs-roformer-368)
    if not only or "separator" in only:
        s6 = stage_root / "separator"
        for fn in ("model_bs_roformer_ep_368_sdr_12.9628.ckpt", "model_bs_roformer_ep_368_sdr_12.9628.yaml"):
            link_file(src_assets / "pymss_weights" / fn, s6 / "opt/rvc/RVC/assets/pymss_weights" / fn)
        specs.append(("separator", "06-model-separator.tar.xz", "PyMSS 人声/伴奏分离模型（BS-RoFormer-368）",
                      "opt/rvc/RVC/assets/pymss_weights/model_bs_roformer_ep_368_sdr_12.9628.ckpt", s6))

    parts_path = build / "bundles-manifest-parts.json"
    parts = json.loads(parts_path.read_text(encoding="utf-8")) if parts_path.is_file() else {}
    for bid, fname, desc, check_rel, sdir in specs:
        check_path = sdir / check_rel
        if not check_path.is_file() or check_path.is_symlink():
            raise RuntimeError(f"Bundle {bid} check target invalid: {check_path}")
        out_file = bundles_out / fname
        t0 = time.time()
        print(f"[bundles] Packing {fname} ...", flush=True)
        if bid == "system":
            pack_system_tar_xz(rootfs, out_file)
        else:
            pack_tar_xz(sdir, out_file)
        compressed = out_file.stat().st_size
        uncompressed = sum(p.stat().st_size for p in check_path.parent.rglob("*") if p.is_file()) if bid != "system" else int(subprocess.check_output(["du", "-sb", "--exclude=include", "--exclude=opt/rvc", str(rootfs)]).split()[0])
        sha = sha256_file(out_file)
        print(f"[bundles] {fname}: compressed={compressed/1e6:.1f}MB uncompressed={uncompressed/1e6:.1f}MB "
              f"ratio={compressed/uncompressed:.3f} took={time.time()-t0:.0f}s sha256={sha[:12]}...", flush=True)
        link_file(out_file, assets_out / "bundles" / fname)
        parts[bid] = {
            "id": bid, "file": fname, "desc": desc,
            "size": compressed, "uncompressed": uncompressed,
            "sha256": sha, "check": check_rel,
        }
        parts_path.write_text(json.dumps(parts, ensure_ascii=False, indent=2), encoding="utf-8")

    order = ["system", "rvc-app", "hubert", "pretrained-v1", "pretrained-v2", "separator"]
    if all(k in parts for k in order):
        manifest = [parts[k] for k in order]
        (assets_out / "bundles.json").write_text(
            json.dumps({"bundles": manifest}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[bundles] All 6 bundles ready. Total compressed size: {sum(m['size'] for m in manifest)/1e9:.3f} GB")
    else:
        print("[bundles] Partial build complete; built so far: " + ", ".join(sorted(parts.keys())))


if __name__ == "__main__":
    main()
