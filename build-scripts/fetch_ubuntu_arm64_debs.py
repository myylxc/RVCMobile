#!/usr/bin/env python3
"""Download selected Ubuntu arm64 packages and their dependency closure, then extract into a rootfs.
No maintainer scripts or mknod are executed; Android proot supplies /dev bindings at runtime.
"""
import concurrent.futures
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

MIRROR = os.environ.get("UBUNTU_MIRROR", "https://mirrors.aliyun.com/ubuntu-ports").rstrip("/")
ARCH = "arm64"


def parse_stanzas(text):
    stanzas, cur = [], {}
    key = None
    for line in text.splitlines():
        if not line.strip():
            if cur:
                stanzas.append(cur)
                cur = {}
            key = None
            continue
        if line.startswith(" ") and key:
            cur[key] += "\n" + line.strip()
        elif ":" in line:
            key, val = line.split(":", 1)
            key = key.strip()
            cur[key] = val.strip()
    if cur:
        stanzas.append(cur)
    return stanzas


def dep_groups(expr):
    if not expr:
        return []
    out, depth, buf = [], 0, []
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        out.append("".join(buf).strip())
    return out


def parse_group(group):
    alts = []
    for alt in group.split("|"):
        alt = alt.strip()
        m = re.match(r"^([a-z0-9][a-z0-9+.-]*)\s*(?::[a-z0-9]+)?\s*(?:\((<<|<=|=|>=|>>)\s*([^)]+)\))?$", alt)
        if m:
            alts.append((m.group(1), m.group(2), m.group(3)))
    return alts


def version_ok(installed, op, want):
    if not op:
        return True
    try:
        code = subprocess.call(["dpkg", "--compare-versions", installed, op, want], stdout=subprocess.DEVNULL)
        return code == 0
    except Exception:
        return True


def main():
    rootfs = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    seeds = sys.argv[3:]
    lists_dir = work / "lists"
    deb_dir = work / "debs"
    lists_dir.mkdir(parents=True, exist_ok=True)
    deb_dir.mkdir(parents=True, exist_ok=True)

    suites = ["noble", "noble-security", "noble-updates"]
    components = ["main", "universe"]
    available = {}
    for suite in suites:
        for comp in components:
            url = f"{MIRROR}/dists/{suite}/{comp}/binary-{ARCH}/Packages.xz"
            xz_path = lists_dir / f"{suite}_{comp}_Packages.xz"
            if not xz_path.exists():
                print("Downloading index", url, flush=True)
                with urllib.request.urlopen(url, timeout=120) as r, open(xz_path, "wb") as f:
                    while True:
                        chunk = r.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            txt = subprocess.check_output(["xz", "-dc", str(xz_path)]).decode("utf-8", "replace")
            for p in parse_stanzas(txt):
                if p.get("Architecture") in (ARCH, "all") and p.get("Filename") and p.get("Package"):
                    available[p["Package"]] = p

    installed = {}
    status = rootfs / "var/lib/dpkg/status"
    if status.exists():
        for p in parse_stanzas(status.read_text(errors="replace")):
            if p.get("Package") and "install ok installed" in p.get("Status", ""):
                installed[p["Package"]] = p.get("Version", "0")

    selected = {}
    queue = list(seeds)
    while queue:
        pkg = queue.pop(0)
        if pkg in selected:
            continue
        cand = available.get(pkg)
        if not cand:
            print("WARNING: package not found in index:", pkg, flush=True)
            continue
        selected[pkg] = cand
        for field in ("Pre-Depends", "Depends"):
            for group in dep_groups(cand.get(field, "")):
                alts = parse_group(group)
                chosen = None
                for name, op, want in alts:
                    if name in installed and version_ok(installed[name], op, want):
                        chosen = "INSTALLED"
                        break
                if chosen == "INSTALLED":
                    continue
                for name, op, want in alts:
                    if name in available:
                        chosen = name
                        break
                if chosen and chosen not in selected:
                    queue.append(chosen)

    print(f"Selected {len(selected)} packages (excluding already installed base packages)", flush=True)

    def fetch(item):
        name, info = item
        dest = deb_dir / Path(info["Filename"]).name
        if not dest.exists() or dest.stat().st_size != int(info.get("Size", dest.stat().st_size if dest.exists() else -1)):
            tmp = dest.with_suffix(".part")
            url = f"{MIRROR}/{info['Filename']}"
            with urllib.request.urlopen(url, timeout=180) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dest)
        return name, dest

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for name, path in ex.map(fetch, selected.items()):
            subprocess.run(["dpkg-deb", "-x", str(path), str(rootfs)], check=True)
    print("Extracted all packages into", rootfs, flush=True)
    total_kb = sum(p.stat().st_size for p in rootfs.rglob("*") if p.is_file() and not p.is_symlink()) // 1024
    print("Rootfs file payload KiB:", total_kb, flush=True)


if __name__ == "__main__":
    main()
