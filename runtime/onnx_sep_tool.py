#!/usr/bin/env python3
"""ONNX vocal/accompaniment separation runner (runs in RVC Mobile proot env via onnxruntime + torch).

Supports two model families (auto-detected from ONNX input shape, overridable via --family):
1) mdx: MDX-Net / UVR ONNX spectrogram models with input [B, 4, dim_f, dim_t]
   (channels = [L_real, L_imag, R_real, R_imag], matching audio-separator STFT).
2) waveform: waveform-domain ONNX models taking [B, C, samples] (or [B, samples]) and returning
   either multiple stem tensors, one [B, S, C, L] stacked tensor, or one stem [B, C, L] (with mix-minus-stem residual).

Outputs all separated tracks and writes result-json with the same schema as separate_tool.py.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio_stereo(path, target_sr=44100):
    """Load audio to [2, samples] float32 at target_sr. Uses soundfile first, pymss loader as fallback."""
    arr = None
    sr = None
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [samples, channels]
        arr = data.T  # [channels, samples]
    except Exception:
        pass
    if arr is None:
        # Fallback for m4a/aac or ffmpeg-decoded formats inside RVC proot env
        rvc_tools = "/opt/rvc/RVC/tools"
        if rvc_tools not in sys.path:
            sys.path.append(rvc_tools)
        from pymss.audio_io import load_audio
        a2, sr2 = load_audio(str(path), sr=target_sr, mono=False)
        arr = np.asarray(a2, dtype=np.float32)
        sr = int(sr2)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] > 2 and arr.shape[1] != 2:
        arr = arr[:2]
    elif arr.shape[1] == 2 and arr.shape[0] != 2:
        arr = arr.T
    if arr.shape[0] == 1:
        arr = np.concatenate([arr, arr], axis=0)
    if int(sr) != int(target_sr):
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sr), int(target_sr))
        arr = resample_poly(arr, int(target_sr) // g, int(sr) // g, axis=-1).astype(np.float32)
    return np.ascontiguousarray(arr[:2], dtype=np.float32), int(target_sr)


def write_track(path, audio_ch_first, sample_rate, fmt):
    """Write [channels, samples] float32 audio atomically. WAV/FLAC via soundfile, mp3/m4a via pymss encoder."""
    import uuid
    out = Path(path)
    tmp = out.parent / f".tmp_{uuid.uuid4().hex}.{fmt}"
    a = np.ascontiguousarray(np.asarray(audio_ch_first, dtype=np.float32))
    if a.ndim == 1:
        a = a[None, :]
    data2d = np.ascontiguousarray(a.T)  # [samples, channels] for soundfile
    try:
        if fmt == "wav":
            sf.write(str(tmp), data2d, int(sample_rate), format="WAV", subtype="PCM_16")
        elif fmt == "flac":
            sf.write(str(tmp), data2d, int(sample_rate), format="FLAC", subtype="PCM_16")
        else:
            # mp3 / m4a: delegate to official pymss_webui encoder
            rvc_root = "/opt/rvc/RVC"
            if rvc_root not in sys.path:
                sys.path.insert(0, rvc_root)
            from tools.pymss_webui import _write_audio
            _write_audio(str(tmp), a.T, int(sample_rate), fmt)
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"音频编码没有生成有效文件：{out.name}")
        os.replace(str(tmp), str(out))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass
    return out


def load_sidecar_config(onnx_path, explicit_cfg=""):
    candidates = []
    if explicit_cfg:
        candidates.append(Path(explicit_cfg))
    p = Path(onnx_path)
    candidates += [p.with_suffix(".yaml"), p.with_suffix(".yml"), Path(str(p) + ".yaml"), Path(str(p) + ".json"), p.with_suffix(".json")]
    for c in candidates:
        if c and c.is_file():
            try:
                if c.suffix.lower() in (".yaml", ".yml"):
                    import yaml
                    data = yaml.load(c.read_text(encoding="utf-8"), Loader=yaml.FullLoader)
                else:
                    data = json.loads(c.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    print(f"[ONNX分离] 已读取旁车配置：{c.name}", flush=True)
                    return data
            except Exception as e:
                print(f"[ONNX分离] 读取旁车配置跳过 {c.name}：{e}", flush=True)
    return {}


def _cfg_get(cfg, *keys, default=None):
    for k in keys:
        if isinstance(cfg, dict) and k in cfg and cfg[k] is not None:
            return cfg[k]
    # Look inside common sub-dicts
    for sub in ("audio", "mdx", "model", "inference"):
        sd = cfg.get(sub) if isinstance(cfg, dict) else None
        if isinstance(sd, dict):
            for k in keys:
                if k in sd and sd[k] is not None:
                    return sd[k]
    return default


def create_session(onnx_path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(threads))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess


def detect_family(sess):
    inputs = sess.get_inputs()
    if not inputs:
        raise RuntimeError("ONNX 模型没有任何输入张量")
    # Prefer main 4D or 3D audio input
    main_in = None
    for i in inputs:
        sh = list(i.shape)
        if len(sh) in (3, 4):
            main_in = i
            break
    if main_in is None:
        main_in = inputs[0]
    sh = list(main_in.shape)
    if len(sh) == 4:
        # [B, C, dim_f, dim_t] spectrogram input -> MDX family (C usually 4)
        return "mdx", main_in.name
    if len(sh) in (2, 3):
        return "waveform", main_in.name
    return "waveform", main_in.name


def stft_pack(mix_ch_last, n_fft, hop, dim_f):
    """mix_ch_last: torch tensor [B, C, samples] -> [B, 2*C, dim_f, frames] float tensor ([real,imag] per channel)."""
    import torch
    b, c, t = mix_ch_last.shape
    win = torch.hann_window(n_fft, periodic=True, device=mix_ch_last.device, dtype=torch.float32)
    x = mix_ch_last.reshape(b * c, t)
    s = torch.stft(x, n_fft=n_fft, hop_length=hop, window=win, center=True, return_complex=True)
    # s complex shape [B*C, n_bins, frames]; convert to [B, C, 2, n_bins, frames] real/imag then flatten ch pairs
    re = s.real.reshape(b, c, s.shape[1], s.shape[2])
    im = s.imag.reshape(b, c, s.shape[1], s.shape[2])
    stacked = torch.stack([re, im], dim=2).reshape(b, c * 2, s.shape[1], s.shape[2])
    return stacked[..., :dim_f, :]


def istft_unpack(spec_pred, n_fft, hop, dim_f):
    """spec_pred tensor/np [B, C*2, dim_f, frames] -> numpy [B, C, samples]."""
    import torch
    import torch.nn.functional as F
    if not torch.is_tensor(spec_pred):
        spec_pred = torch.tensor(np.asarray(spec_pred), dtype=torch.float32)
    b, c2, f, t = spec_pred.shape
    n_bins = n_fft // 2 + 1
    if f < n_bins:
        pad = torch.zeros((b, c2, n_bins - f, t), dtype=spec_pred.dtype, device=spec_pred.device)
        spec_pred = torch.cat([spec_pred, pad], dim=2)
    spec_pred = spec_pred[..., :n_bins, :]
    c = c2 // 2
    resh = spec_pred.reshape(b, c, 2, n_bins, t)
    comp = torch.complex(resh[:, :, 0], resh[:, :, 1])
    comp_flat = comp.reshape(b * c, n_bins, t)
    win = torch.hann_window(n_fft, periodic=True, device=spec_pred.device, dtype=torch.float32)
    out = torch.istft(comp_flat, n_fft=n_fft, hop_length=hop, window=win, center=True, return_complex=False)
    return out.reshape(b, c, -1).detach().cpu().numpy()


def separate_mdx(sess, input_name, mix, args, cfg):
    inp = sess.get_inputs()[0] if input_name not in [i.name for i in sess.get_inputs()] else [i for i in sess.get_inputs() if i.name == input_name][0]
    sh = list(inp.shape)
    dim_f = int(sh[2]) if len(sh) > 2 and isinstance(sh[2], int) and sh[2] > 16 else int(_cfg_get(cfg, "dim_f", "mdx_dim_f_set", default=2048) or 2048)
    dim_t = int(sh[3]) if len(sh) > 3 and isinstance(sh[3], int) and sh[3] > 0 else int(_cfg_get(cfg, "dim_t", "segment_size", "mdx_dim_t_set", default=256) or 256)
    # If config only provided exponent for dim_t (mdx_dim_t_set is exponent in audio-separator)
    if isinstance(sh[3], (int, np.integer)) is False and "dim_t" not in cfg and "segment_size" not in cfg and "mdx_dim_t_set" in cfg:
        val = int(cfg["mdx_dim_t_set"])
        dim_t = (2 ** val) if val < 16 else val
    n_fft = int(args.n_fft or _cfg_get(cfg, "n_fft", "mdx_n_fft_scale_set", default=0) or 0)
    if n_fft <= 0:
        n_fft = dim_f * 2
    if (n_fft // 2 + 1) < dim_f:
        n_fft = dim_f * 2
    hop = int(args.hop_size or _cfg_get(cfg, "hop_length", "hop_size", default=1024) or 1024)
    compensate = float(args.compensate if args.compensate != 1.035 else (_cfg_get(cfg, "compensate", default=1.035) or 1.035))
    overlap = float(_cfg_get(cfg, "overlap", default=args.overlap) or args.overlap)
    overlap = min(max(overlap, 0.0), 0.95)

    chunk_size = hop * (dim_t - 1)
    trim = n_fft // 2
    gen_size = max(hop, chunk_size - 2 * trim)
    print(f"[ONNX分离] MDX 参数：dim_f={dim_f}, dim_t={dim_t}, n_fft={n_fft}, hop={hop}, overlap={overlap}, compensate={compensate}", flush=True)

    mix_t = mix.astype(np.float32)
    n_sample = mix_t.shape[1]
    pad = gen_size + trim - (n_sample % gen_size)
    mixture = np.concatenate((
        np.zeros((2, trim), dtype=np.float32),
        mix_t,
        np.zeros((2, max(pad, 1)), dtype=np.float32),
        np.zeros((2, trim), dtype=np.float32),
    ), axis=1)
    step = max(1, int((1.0 - overlap) * chunk_size))
    result = np.zeros((1, 2, mixture.shape[-1]), dtype=np.float32)
    divider = np.zeros((1, 2, mixture.shape[-1]), dtype=np.float32)

    starts = list(range(0, max(1, mixture.shape[-1] - chunk_size + 1), step))
    # Ensure coverage to end of mixture
    last_start = max(0, mixture.shape[-1] - chunk_size)
    if not starts or starts[-1] < last_start:
        starts.append(last_start)

    total = len(starts)
    for idx, st in enumerate(starts):
        end = min(st + chunk_size, mixture.shape[-1])
        cur_len = end - st
        chunk = mixture[:, st:end].copy()
        if cur_len < chunk_size:
            chunk = np.concatenate([chunk, np.zeros((2, chunk_size - cur_len), dtype=np.float32)], axis=1)
        import torch
        xt = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0)
        spek_t = stft_pack(xt, n_fft, hop, dim_f)
        spek_np = spek_t.numpy()
        if spek_np.shape[2] >= 3:
            spek_np[:, :, :3, :] = 0.0
        pred = sess.run(None, {input_name: spek_np.astype(np.float32)})[0]
        wav = istft_unpack(pred, n_fft, hop, dim_f)[0]  # [2, samples]
        if wav.shape[1] < chunk_size:
            wav = np.concatenate([wav, np.zeros((2, chunk_size - wav.shape[1]), dtype=np.float32)], axis=1)
        wav = wav[:, :chunk_size]
        win = np.hanning(cur_len).astype(np.float32)[None, :] if overlap != 0 else np.ones((1, cur_len), dtype=np.float32)
        result[0, :, st:end] += wav[:, :cur_len] * win
        divider[0, :, st:end] += win
        if (idx + 1) % 10 == 0 or idx == total - 1:
            print(f"[ONNX分离] 进度 {idx + 1}/{total} 块", flush=True)

    divider = np.maximum(divider, 1e-8)
    res = (result / divider)[0]  # [2, samples_padded]
    res = res[:, trim:-trim] if res.shape[-1] > 2 * trim else res
    primary = np.ascontiguousarray(res[:, :n_sample], dtype=np.float32)
    residual = mix_t[:, :primary.shape[1]] - primary * compensate
    return primary, residual


def _match_len(arr, target_len):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape[-1] > target_len:
        return arr[..., :target_len]
    if arr.shape[-1] < target_len:
        pad_w = [(0, 0)] * (arr.ndim - 1) + [(0, target_len - arr.shape[-1])]
        return np.pad(arr, pad_w)
    return arr


def separate_waveform(sess, input_name, mix, args, cfg):
    inp_list = sess.get_inputs()
    inp = [i for i in inp_list if i.name == input_name][0] if input_name else inp_list[0]
    sh = list(inp.shape)
    is_mono = len(sh) == 3 and sh[1] == 1
    chunk_len = int(args.chunk_size or _cfg_get(cfg, "chunk_size", "segment_samples", default=0) or 0)
    if chunk_len <= 0 and len(sh) >= 3 and isinstance(sh[-1], int) and sh[-1] > 1024:
        chunk_len = int(sh[-1])
    if chunk_len <= 0:
        chunk_len = 352800
    overlap = min(max(float(args.overlap or 0.25), 0.0), 0.9)
    step = max(1, int(chunk_len * (1.0 - overlap)))
    n_total = mix.shape[1]
    num_stems = None
    stems_acc = []
    div_acc = np.zeros(n_total, dtype=np.float32)
    win1d = np.maximum(np.hanning(chunk_len).astype(np.float32), 1e-4)

    starts = list(range(0, max(1, n_total), step))
    total = len(starts)
    out_names = [o.name for o in sess.get_outputs()]

    for idx, st in enumerate(starts):
        part = mix[:, st:st + chunk_len]
        cur = part.shape[1]
        if cur < chunk_len:
            part = np.concatenate([part, np.zeros((part.shape[0], chunk_len - cur), dtype=np.float32)], axis=1)
        if is_mono:
            feed_arr = ((part[0] + part[1]) * 0.5)[None, None, :].astype(np.float32)
        else:
            if len(sh) == 2:
                feed_arr = ((part[0] + part[1]) * 0.5)[None, :].astype(np.float32)
            else:
                feed_arr = part[None, ...].astype(np.float32)  # [1, 2, L]
        outs = sess.run(out_names, {input_name: feed_arr})
        parsed = _extract_stems_from_outputs(outs, chunk_len, cfg)
        if num_stems is None:
            num_stems = len(parsed)
            stems_acc = [np.zeros((2, n_total), dtype=np.float32) for _ in range(num_stems)]
            print(f"[ONNX分离] 波形模型识别到 {num_stems} 路输出音轨，chunk={chunk_len} 样本", flush=True)
        for s_i in range(num_stems):
            st_wav = parsed[min(s_i, len(parsed) - 1)]
            if st_wav.shape[0] == 1 and not is_mono:
                st_wav = np.concatenate([st_wav, st_wav], axis=0)
            if st_wav.shape[0] > 2:
                st_wav = st_wav[:2]
            seg = st_wav[:, :cur]
            end_idx = min(n_total, st + cur)
            seg = _match_len(seg, end_idx - st)
            stems_acc[s_i][:, st:end_idx] += seg * win1d[None, :cur]
        div_acc[st:min(n_total, st + cur)] += win1d[:cur]
        if (idx + 1) % 10 == 0 or idx == total - 1:
            print(f"[ONNX分离] 进度 {idx + 1}/{total} 块", flush=True)

    div_acc = np.maximum(div_acc, 1e-6)
    stems_out = [np.ascontiguousarray(s / div_acc[None, :], dtype=np.float32) for s in stems_acc]
    # Residual fallback: if model returned 1 stem only, second stem = mix - stem
    if len(stems_out) == 1:
        stems_out.append(np.ascontiguousarray(mix[:, :stems_out[0].shape[1]] - stems_out[0], dtype=np.float32))
    return stems_out


def _extract_stems_from_outputs(outs, target_len, cfg):
    stems_cfg = _cfg_get(cfg, "stems", "instruments", "sources", default=None)
    # Multiple outputs: each is one stem [1, C, L] or [1, L, C]
    if len(outs) >= 2:
        tracks = []
        for o in outs[:8]:
            tracks.append(_to_ch_first(o, target_len))
        return tracks
    o = outs[0]
    arr = np.asarray(o)
    # Rank 4 stacked stems [1, S, C, L] or [1, 2, S, L]
    if arr.ndim == 4:
        if arr.shape[1] <= 16 and arr.shape[2] in (1, 2):  # [1, S, C, L]
            return [arr[0, i] for i in range(arr.shape[1])]
        if arr.shape[1] in (1, 2) and arr.shape[2] <= 16:  # [1, C, S, L]
            return [arr[0, :, i, :] for i in range(arr.shape[2])]
    arr3 = _to_ch_first(o, target_len)
    return [arr3]


def _to_ch_first(arr, target_len):
    a = np.asarray(arr, dtype=np.float32)
    while a.ndim > 3:
        a = a[0]
    if a.ndim == 3:
        a = a[0]
    if a.ndim == 1:
        a = a[None, :]
    # Decide orientation: channel dim should be small (<=4)
    if a.shape[0] > 4 and a.shape[1] <= 4:
        a = a.T
    return np.ascontiguousarray(a, dtype=np.float32)


def stem_label_cn(stem, all_keys, idx):
    s = str(stem).lower()
    keys_l = {str(k).lower() for k in all_keys}
    if s in ("vocals", "vocal", "voice"):
        return "人声"
    if s in ("instrumental", "accompaniment", "other", "no_vocals"):
        if s == "other" and "vocals" not in keys_l:
            return "伴奏或剩余声部"
        return "伴奏"
    if idx == 0:
        return "人声"
    if idx == 1:
        return "伴奏"
    return f"音轨{idx + 1}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--format", default="wav", choices=["wav", "flac", "mp3", "m4a"])
    ap.add_argument("--name-prefix", default="audio")
    ap.add_argument("--family", default="auto", choices=["auto", "mdx", "waveform"])
    ap.add_argument("--primary", default="auto", choices=["auto", "vocals", "instrumental"])
    ap.add_argument("--config", default="")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--compensate", type=float, default=1.035)
    ap.add_argument("--n-fft", type=int, default=0)
    ap.add_argument("--hop-size", type=int, default=0)
    ap.add_argument("--chunk-size", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("RVC_CPU_THREADS", "4")))
    ap.add_argument("--result-json", required=True)
    args = ap.parse_args()

    th = max(1, min(64, int(args.threads)))
    os.environ["OMP_NUM_THREADS"] = str(th)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        import torch
        torch.set_num_threads(th)
    except Exception:
        pass

    onnx_p = Path(args.onnx)
    if not onnx_p.is_file():
        raise FileNotFoundError(f"ONNX 分离模型不存在：{onnx_p}")

    cfg = load_sidecar_config(args.onnx, args.config)
    sr = int(_cfg_get(cfg, "sample_rate", "sr", default=44100) or 44100)
    sess = create_session(args.onnx, th)
    family = args.family
    in_name = sess.get_inputs()[0].name
    if family == "auto":
        family, in_name = detect_family(sess)
    else:
        # Pick matching input for chosen family
        for cand in sess.get_inputs():
            if family == "mdx" and len(cand.shape) == 4:
                in_name = cand.name
                break
            if family == "waveform" and len(cand.shape) in (2, 3):
                in_name = cand.name
                break
    print(f"[ONNX分离] 加载模型：{onnx_p.name} | family={family} | 输入={in_name} shape={sess.get_inputs()[0].shape}", flush=True)

    mix, sr_used = load_audio_stereo(args.input, sr)
    print(f"[ONNX分离] 音频读取完成：{mix.shape[1] / sr_used:.1f} 秒 @ {sr_used} Hz", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []

    if family == "mdx":
        primary, residual = separate_mdx(sess, in_name, mix, args, cfg)
        l = onnx_p.name.lower()
        primary_role = args.primary
        if primary_role == "auto":
            primary_role = "instrumental" if ("inst" in l or "伴奏" in l) else "vocals"
        if primary_role == "instrumental":
            lbls = ("伴奏（主输出）", "人声（残差）")
        else:
            lbls = ("人声（主输出）", "伴奏（残差）")
        tracks = [primary, residual]
        labels = lbls
        print(f"[ONNX分离] 主输出判定为：{labels[0]}；残差轨为：{labels[1]}", flush=True)
        used = set()
        for t, lbl in zip(tracks, labels):
            fname_lbl = lbl.replace("（", "_").replace("）", "")
            fname = f"{args.name_prefix}_{fname_lbl}.{args.format}"
            final_p = write_track(out_dir / fname, t, sr_used, args.format)
            items.append({"stem": lbl, "label": lbl, "fileName": fname, "size": final_p.stat().st_size})
            print(f"[ONNX分离] 已保存：{fname}（{final_p.stat().st_size/1048576:.1f} MB）", flush=True)
    else:
        stems = separate_waveform(sess, in_name, mix, args, cfg)
        # Assign default stem keys
        keys = ["vocals", "instrumental"] if len(stems) == 2 else [f"stem{i}" for i in range(len(stems))]
        labels = [stem_label_cn(keys[i], keys, i) for i in range(len(stems))]
        used = set()
        for t, lbl in zip(stems, labels):
            uniq = lbl if lbl not in used else f"{lbl}_{len(used)}"
            used.add(uniq)
            safe_lbl = uniq.replace("/", "_").replace(" ", "")
            fname = f"{args.name_prefix}_{safe_lbl}.{args.format}"
            final_p = write_track(out_dir / fname, t, sr_used, args.format)
            items.append({"stem": lbl, "label": lbl, "fileName": fname, "size": final_p.stat().st_size})
            print(f"[ONNX分离] 已保存：{fname}（{final_p.stat().st_size/1048576:.1f} MB）", flush=True)

    Path(args.result_json).write_text(json.dumps({"engine": "onnx", "family": family, "tracks": items}, ensure_ascii=False), encoding="utf-8")
    print("[ONNX分离] 全部音轨保存完成。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
