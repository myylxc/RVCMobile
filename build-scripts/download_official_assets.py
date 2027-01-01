#!/usr/bin/env python3
"""Resumable download + SHA-256 verification of official RVC models."""
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

RVC_REPO = "lj1995/VoiceConversionWebUI"
HF_BASE = f"https://huggingface.co/{RVC_REPO}/resolve/main"
ASTRAF0_URL = "https://raw.githubusercontent.com/KdaiP/AstraF0/f1b4d62dc9e71cae825133b83aad1dfa58d81478/astraf0/astraf0.pt"

PRETRAINED = [
    f"{group}/{kind}{sr}.pth"
    for group in ("pretrained", "pretrained_v2")
    for sr in ("32k", "40k", "48k")
    for kind in ("f0G", "f0D", "G", "D")
]
HF_FILES = [
    "hubert_base/config.json",
    "hubert_base/preprocessor_config.json",
    "hubert_base/pytorch_model.bin",
] + PRETRAINED + [
    "pymss_weights/model_bs_roformer_ep_368_sdr_12.9628.ckpt",
    "pymss_weights/model_bs_roformer_ep_368_sdr_12.9628.yaml",
    "mute.zip",
]


def sha256_file(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def download(url: str, dest: Path, expected_size=None, expected_sha=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if (expected_size is None or dest.stat().st_size == expected_size) and (expected_sha is None or sha256_file(dest) == expected_sha):
            print("OK cached", dest.name, flush=True)
            return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 7):
        pos = part.stat().st_size if part.exists() else 0
        headers = {}
        if pos:
            headers["Range"] = f"bytes={pos}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=90) as r, open(part, "ab" if pos and r.status == 206 else "wb") as out:
                total = (pos if pos and r.status == 206 else 0) + int(r.headers.get("Content-Length", 0) or 0)
                done = pos if pos and r.status == 206 else 0
                last = time.time()
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 15:
                        print(f"  {dest.name}: {done/1024/1024:.1f}/{total/1024/1024:.1f} MB", flush=True)
                        last = time.time()
            if expected_size is not None and part.stat().st_size != expected_size:
                raise RuntimeError(f"size mismatch {part.stat().st_size} != {expected_size}")
            if expected_sha:
                got = sha256_file(part)
                if got.lower() != expected_sha.lower():
                    raise RuntimeError(f"sha256 mismatch {got} != {expected_sha}")
            part.replace(dest)
            print("DONE", dest.name, f"{dest.stat().st_size/1024/1024:.2f} MB", flush=True)
            return
        except Exception as e:
            print(f"RETRY {attempt} {dest.name}: {e}", flush=True)
            time.sleep(3 * attempt)
    raise RuntimeError("Download failed: " + url)


def main():
    dest_root = Path(sys.argv[1]).resolve()
    work = dest_root.parent / "rvc-src-assets"
    work.mkdir(parents=True, exist_ok=True)
    api = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{RVC_REPO}?blobs=true", timeout=60))
    meta = {s["rfilename"]: s for s in api["siblings"]}
    manifest = []
    for rel in HF_FILES:
        m = meta[rel]
        lfs = m.get("lfs") or {}
        size = lfs.get("size") or m.get("size")
        sha = lfs.get("oid")
        target = work / rel
        download(f"{HF_BASE}/{rel}?download=true", target, size, sha)
        if rel == "mute.zip":
            import zipfile
            with zipfile.ZipFile(target) as z:
                z.extractall(work)
            for p in sorted(work.rglob("mute/*")):
                if p.is_file() and p.suffix == ".wav":
                    manifest.append({"path": "logs/" + p.relative_to(work).as_posix(), "file": str(p), "size": p.stat().st_size, "sha256": sha256_file(p)})
            continue
        manifest.append({"path": "assets/" + rel, "file": str(target), "size": target.stat().st_size, "sha256": sha or sha256_file(target)})

    af_dest = work / "astraf0.pt"
    download(ASTRAF0_URL, af_dest)
    manifest.append({"path": "assets/astraf0.pt", "file": str(af_dest), "size": af_dest.stat().st_size, "sha256": sha256_file(af_dest)})

    # Default separation preset: bundled "去伴奏" model placed first so official pymss_names[0] works offline.
    manifest_path = dest_root / "manifest.json"
    dest_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Manifest written:", manifest_path, "items:", len(manifest), flush=True)


if __name__ == "__main__":
    main()
