#!/usr/bin/env python3
"""Standalone vocal/accompaniment separation supporting built-in presets AND user-imported PyMSS models.

Uses pymss.MSSeparator directly (not MSSTBatchSeparator's fixed stem-pair check) so any stem set
returned by the model is saved to files. Auto-detects model_type via official model_catalog.json,
filename hints, or yaml metadata, with an explicit --model-type override as last resort.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

RVC_ROOT = Path("/opt/rvc/RVC")
PYMSS_WEIGHTS = RVC_ROOT / "assets/pymss_weights"
CATALOG_JSON = RVC_ROOT / "tools/pymss/resources/model_catalog.json"

# model_id -> (model_type, overlap_size, batch_size) from official tools/pymss_webui.py MODEL_SPECS
PRESETS = {
    "vocals-bs-roformer-368": ("bs_roformer", 264600, 1),
    "vocals-bs-roformer-317": ("bs_roformer", 176400, 1),
    "karaoke-mel-roformer-10.1956": ("mel_band_roformer", 264600, 1),
    "dereverb-less-aggressive-18.8050": ("mel_band_roformer", 176400, 1),
    "dereverb-anvuew-19.1729": ("mel_band_roformer", 176400, 1),
}

KNOWN_TYPES = [
    "bs_roformer", "mel_band_roformer", "bs_roformer_hyperace", "vr", "htdemucs",
    "scnet", "bandit", "bandit_v2", "apollo", "demucs", "legacy_demucs", "legacy_tasnet",
]


def load_catalog(catalog_path=None):
    p = Path(catalog_path) if catalog_path else CATALOG_JSON
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [x for x in raw if isinstance(x, dict)]
        if isinstance(raw, dict):
            m = raw.get("models")
            if isinstance(m, list):
                return [x for x in m if isinstance(x, dict)]
            for v in raw.values():
                if isinstance(v, list) and v and isinstance(v[0], dict) and "name" in v[0]:
                    return [x for x in v if isinstance(x, dict)]
    except Exception:
        pass
    return []


def match_catalog_entry(ckpt_name, catalog):
    bn = Path(ckpt_name).name.lower()
    stem = Path(bn).stem.lower()
    for it in catalog:
        names = {str(it.get("name", "")).lower(), Path(str(it.get("relpath", ""))).name.lower()}
        for a in it.get("aliases") or ():
            if a:
                names.add(str(a).lower())
        if bn in names or stem in names:
            return it
    for it in catalog:
        relpath = str(it.get("relpath", ""))
        for a in it.get("aliases") or ():
            s = str(a).lower()
            if s and (s == stem or relpath.lower().startswith(s + "/")):
                return it
    return None


def guess_model_type_from_name(ckpt_name):
    l = Path(ckpt_name).name.lower().replace("-", "_")
    if "mel_band_roformer" in l or "melband" in l or "mel_roformer" in l:
        return "mel_band_roformer"
    if "bs_roformer_hyperace" in l or "hyperace" in l:
        return "bs_roformer"
    if "bs_roformer" in l or "bsroformer" in l:
        return "bs_roformer"
    if "bandit_v2" in l or "banditv2" in l:
        return "bandit_v2"
    if "bandit" in l:
        return "bandit"
    if "htdemucs" in l or "ht_demucs" in l or "hdemucs" in l:
        return "htdemucs"
    if "demucs" in l or "tasnet" in l:
        return "legacy_demucs" if "tasnet" not in l else "legacy_tasnet"
    if "scnet" in l:
        return "scnet"
    if "apollo" in l:
        return "apollo"
    if re.search(r"(^|[_\W])([1-4]band|vr)([_\W]|$)", l):
        return "vr"
    return ""


def resolve_model_type(model_type_arg, ckpt_path, yaml_path, catalog=None):
    if model_type_arg and model_type_arg != "auto":
        return model_type_arg
    cat = catalog if catalog is not None else load_catalog()
    hit = match_catalog_entry(Path(ckpt_path).name, cat)
    if hit and hit.get("model_type"):
        return str(hit["model_type"])
    guessed = guess_model_type_from_name(ckpt_name=Path(ckpt_path).name)
    if guessed:
        return guessed
    try:
        import yaml
        data = yaml.load(Path(yaml_path).read_text(encoding="utf-8"), Loader=yaml.FullLoader)
        if isinstance(data, dict):
            for k in ("model_type", "modelType"):
                if isinstance(data.get(k), str) and data[k] in KNOWN_TYPES:
                    return data[k]
            for sub in ("model", "network", "model_params"):
                sd = data.get(sub)
                if isinstance(sd, dict):
                    for k in ("model_type", "type", "arch"):
                        if isinstance(sd.get(k), str) and sd[k] in KNOWN_TYPES:
                            return sd[k]
    except Exception as e:
        print(f"[分离] 读取 yaml 结构提示跳过：{e}", flush=True)
    raise RuntimeError(
        "无法自动识别该分离模型的网络结构 model_type。请在分离页把「模型结构 model_type」"
        "从「自动识别」手动改为对应结构（bs_roformer / mel_band_roformer / vr / htdemucs / scnet 等）后重试。"
    )


def stem_label(stem, all_keys):
    s = stem.lower()
    keys_l = {k.lower() for k in all_keys}
    if s in ("vocals", "vocal", "voice"):
        return "人声"
    if s in ("instrumental", "accompaniment", "no_vocals", "novocals", "inst"):
        return "伴奏"
    if s == "other":
        return "伴奏" if ("vocals" in keys_l or "vocal" in keys_l) else "其他声部"
    if s == "karaoke":
        return "主旋律人声"
    if s == "noreverb":
        return "去混响人声"
    if s == "reverb":
        return "混响声部"
    return stem


def import_pymss_webui():
    """Import tools.pymss_webui safely: its top-level argparse must not see our CLI flags."""
    import importlib
    saved_argv = sys.argv
    try:
        sys.argv = [saved_argv[0] if saved_argv else "separate_tool.py"]
        return importlib.import_module("tools.pymss_webui")
    finally:
        sys.argv = saved_argv


def run_separation(args):
    th = max(1, min(64, args.threads))
    for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(th)
    sys.path.insert(0, str(RVC_ROOT))
    if str(RVC_ROOT / "tools") not in sys.path:
        sys.path.append(str(RVC_ROOT / "tools"))
    os.chdir(str(RVC_ROOT))
    os.environ.setdefault("weight_pymss_root", str(PYMSS_WEIGHTS))

    import torch
    torch.set_num_threads(th)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    print(f"[分离] PyTorch CPU 线程：{torch.get_num_threads()}", flush=True)

    ckpt = Path(args.ckpt)
    yml = Path(args.yaml)
    if not ckpt.is_file():
        raise FileNotFoundError(f"模型权重不存在：{ckpt}")
    if not yml.is_file():
        raise FileNotFoundError(f"模型配置 .yaml 不存在：{yml}（请为模型配对正确的 .yaml）")

    model_type = resolve_model_type(args.model_type, ckpt, yml)
    print(f"[分离] 权重：{ckpt.name} | 配置：{yml.name} | model_type={model_type}", flush=True)

    _pw = import_pymss_webui()
    AUDIO_PARAMS, _write_audio = _pw.AUDIO_PARAMS, _pw._write_audio
    from pymss import MSSeparator, load_audio

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlap = args.overlap_size if args.overlap_size > 0 else (176400 if "roformer" in model_type else 264600)
    overlap = min(overlap, 300000)
    bs = max(1, min(8, args.batch_size))
    print(f"[分离] 加载模型到内存（batch_size={bs}, overlap_size={overlap}, format={args.format}）…", flush=True)

    sep = MSSeparator(
        model_type=model_type,
        model_path=str(ckpt),
        config_path=str(yml),
        device="cpu",
        device_ids=[0],
        output_format=args.format,
        use_tta=False,
        store_dirs={},
        audio_params=AUDIO_PARAMS,
        logger=None,
        debug=False,
        progress_callback=None,
        inference_params={
            "batch_size": bs,
            "chunk_size": 352800,
            "overlap_size": overlap,
            "standardize": False,
            "normalize": False,
            "use_amp": False,
            "model_dtype": "float32",
            "cuda_attention_backend": "default",
        },
    )
    try:
        mix, sr = load_audio(args.input, sr=44100, mono=False)
        print(f"[分离] 开始推理分离（音频时长约 {len(mix)/sr:.1f} 秒）…", flush=True)
        results = sep.separate(mix, pbar=False)
        if not results:
            raise RuntimeError("模型未返回任何音轨")
        print(f"[分离] 模型输出音轨键：{', '.join(results.keys())}", flush=True)
        items = []
        used_labels = set()
        all_keys = list(results.keys())
        for stem_key, audio in results.items():
            lbl = stem_label(stem_key, all_keys)
            if lbl in used_labels:
                lbl = f"{lbl}_{stem_key}"
            used_labels.add(lbl)
            fname = f"{args.name_prefix}_{lbl}.{args.format}"
            final_path = out_dir / fname
            import uuid
            tmp_path = out_dir / f".tmp_{uuid.uuid4().hex}.{args.format}"
            try:
                _write_audio(str(tmp_path), audio, sr, args.format)
                if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                    raise RuntimeError(f"音轨编码为空：{fname}")
                os.replace(str(tmp_path), str(final_path))
            finally:
                if tmp_path.exists():
                    try: tmp_path.unlink()
                    except Exception: pass
            items.append({"stem": stem_key, "label": lbl, "fileName": fname, "size": final_path.stat().st_size})
            print(f"[分离] 已保存音轨：{fname}（{final_path.stat().st_size/1048576:.1f} MB）", flush=True)
        Path(args.result_json).write_text(json.dumps({"model_type": model_type, "tracks": items}, ensure_ascii=False), encoding="utf-8")
        print("[分离] 全部音轨保存完成。", flush=True)
        return 0
    finally:
        try:
            sep.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--model-type", default="auto")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--format", default="wav", choices=["wav", "flac", "mp3", "m4a"])
    ap.add_argument("--name-prefix", default="audio")
    ap.add_argument("--overlap-size", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("RVC_CPU_THREADS", "4")))
    ap.add_argument("--result-json", required=True)
    args = ap.parse_args()
    return run_separation(args)


if __name__ == "__main__":
    raise SystemExit(main())
