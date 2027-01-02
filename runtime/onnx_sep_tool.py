#!/usr/bin/env python3
"""Low-memory ONNX vocal/accompaniment separation runner (runs in RVC Mobile proot env via onnxruntime + torch).

Key memory design (prevents Android LMK / kernel OOM SIGKILL exit 137 on multi-minute songs & 4-stem models):
- Accumulators and overlap dividers live in disk-backed numpy.memmap files inside --out-dir, not heap RAM.
- onnxruntime CPU mem-arena disabled (frees intermediates after each run) and weight prepacking disabled
  (prevents ~2x model weight RAM during graph optimization).
- Tracks written in 10-second streaming blocks via soundfile (wav/flac) with no full-song float copy.

Supports:
1) mdx: MDX-Net / UVR spectrogram ONNX models, input [B, 4, dim_f, dim_t]
   (channels [L_real, L_imag, R_real, R_imag]); outputs primary + residual (mix - primary*compensate).
2) waveform: waveform-domain ONNX models taking [B, C, L] or [B, L], with:
   - multiple separate output tensors (one per stem), or
   - single stacked output [B, S, C, L] (or [B, C, S, L]), or
   - single stem output [B, C, L] (+ residual mix - stem).
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


# Official Demucs / UVR 4-stem default source order
DEFAULT_4STEM_KEYS = ["drums", "bass", "other", "vocals"]


def load_audio_stereo(path, target_sr=44100):
    """Load audio to [2, samples] float32 at target_sr. Uses soundfile first, pymss loader as fallback."""
    arr = None
    sr = None
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        arr = data.T
    except Exception:
        pass
    if arr is None:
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


def write_track(path, audio_ch_first, sample_rate, fmt, extra_blocks=None):
    """Stream-write [channels, samples] (ndarray or memmap view) to out path atomically in 10s blocks.
    extra_blocks: optional iterable of (label_arr_callable) not used; kept simple for block_provider override.
    """
    import uuid
    out = Path(path)
    tmp = out.parent / f".tmp_{uuid.uuid4().hex}.{fmt}"
    a = audio_ch_first
    n_ch = int(a.shape[0])
    n_samples = int(a.shape[1])
    sr = int(sample_rate)
    block = max(1024, sr * 10)
    try:
        if fmt in ("wav", "flac"):
            fmt_name = "WAV" if fmt == "wav" else "FLAC"
            with sf.SoundFile(str(tmp), mode="w", samplerate=sr, channels=n_ch, format=fmt_name, subtype="PCM_16") as sfw:
                for s in range(0, n_samples, block):
                    blk = np.asarray(a[:, s:min(n_samples, s + block)], dtype=np.float32)
                    sfw.write(np.ascontiguousarray(blk.T))
        else:
            # mp3 / m4a via official pymss_webui encoder inside RVC proot (transient array copy acceptable)
            rvc_root = "/opt/rvc/RVC"
            if rvc_root not in sys.path:
                sys.path.insert(0, rvc_root)
            _write_audio = _import_pymss_webui()._write_audio
            _write_audio(str(tmp), np.asarray(a, dtype=np.float32).T, sr, fmt)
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


def write_sum_track(path, memmaps, idx_list, sample_rate, fmt):
    """Stream-write elementwise sum of selected memmaps without allocating full-song sum array."""
    import uuid
    out = Path(path)
    tmp = out.parent / f".tmp_{uuid.uuid4().hex}.{fmt}"
    if not idx_list:
        raise ValueError("伴奏合并源为空")
    base = memmaps[0]
    n_ch, n_samples = int(base.shape[0]), int(base.shape[1])
    sr = int(sample_rate)
    block = max(1024, sr * 10)
    try:
        if fmt in ("wav", "flac"):
            fmt_name = "WAV" if fmt == "wav" else "FLAC"
            with sf.SoundFile(str(tmp), mode="w", samplerate=sr, channels=n_ch, format=fmt_name, subtype="PCM_16") as sfw:
                for s in range(0, n_samples, block):
                    e = min(n_samples, s + block)
                    blk = np.zeros((n_ch, e - s), dtype=np.float32)
                    for i in idx_list:
                        blk += np.asarray(memmaps[i][:, s:e], dtype=np.float32)
                    sfw.write(np.ascontiguousarray(blk.T))
        else:
            rvc_root = "/opt/rvc/RVC"
            if rvc_root not in sys.path:
                sys.path.insert(0, rvc_root)
            _write_audio = _import_pymss_webui()._write_audio
            total = np.zeros((n_ch, n_samples), dtype=np.float32)
            for i in idx_list:
                total += np.asarray(memmaps[i], dtype=np.float32)
            _write_audio(str(tmp), total.T, sr, fmt)
            del total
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
    for sub in ("audio", "mdx", "model", "inference", "model_data"):
        sd = cfg.get(sub) if isinstance(cfg, dict) else None
        if isinstance(sd, dict):
            for k in keys:
                if k in sd and sd[k] is not None:
                    return sd[k]
    return default


def _import_pymss_webui():
    """Import tools.pymss_webui without letting its module-level argparse reject CLI args."""
    import importlib
    saved_argv = sys.argv
    try:
        sys.argv = [saved_argv[0] if saved_argv else "onnx_sep_tool.py"]
        return importlib.import_module("tools.pymss_webui")
    finally:
        sys.argv = saved_argv


def _rss_mb():
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def create_session(onnx_path, threads, graph_opt="off", low_mem=True):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(threads))
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # Eliminate both major sources of multi-hundred-MB static/preallocated buffers in ORT:
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    if graph_opt == "off":
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    elif graph_opt == "basic":
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    else:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        so.add_session_config_entry("session.disable_prepacking", "1" if low_mem else "0")
    except Exception:
        pass
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess


class AudioStream:
    """Streams stereo [2, count] float32 blocks from disk without holding the whole song in RAM."""
    def __init__(self, path, target_sr, scratch_dir):
        self.sf = None
        self.tmp_path = None
        self.sr = int(target_sr)
        self.total = 0
        self.ch = 2
        try:
            cand = sf.SoundFile(str(path), mode="r")
            if int(cand.samplerate) == int(target_sr) and int(cand.channels) >= 1:
                self.sf = cand
                self.total = int(len(cand))
                self.ch = int(cand.channels)
            else:
                cand.close()
        except Exception:
            self.sf = None
        if self.sf is None:
            arr, sr2 = load_audio_stereo(path, target_sr)
            self.sr = int(sr2)
            tmp_wav = Path(scratch_dir) / f".in_decoded_{os.getpid()}.wav"
            sf.write(str(tmp_wav), np.asarray(arr, dtype=np.float32).T, self.sr, subtype="FLOAT", format="WAV")
            del arr
            self.tmp_path = tmp_wav
            self.sf = sf.SoundFile(str(tmp_wav), mode="r")
            self.total = int(len(self.sf))
            self.ch = int(self.sf.channels)

    def read_block(self, start, count):
        start = max(0, int(start))
        count = int(count)
        out = np.zeros((2, count), dtype=np.float32)
        if start >= self.total or count <= 0:
            return out
        avail = min(count, self.total - start)
        try:
            self.sf.seek(start)
            data = self.sf.read(avail, dtype="float32", always_2d=True)  # [frames, ch]
            if data.shape[0] > 0:
                arr = data.T
                if arr.shape[0] == 1:
                    arr = np.concatenate([arr, arr], axis=0)
                arr = arr[:2]
                got = min(arr.shape[1], avail)
                out[:, :got] = arr[:, :got]
        except Exception as e:
            print(f"[ONNX分离] 音频块读取警告 start={start}: {e}", flush=True)
        return out

    def close(self):
        try:
            if self.sf is not None:
                self.sf.close()
        except Exception:
            pass
        self.sf = None
        if self.tmp_path is not None:
            try:
                Path(self.tmp_path).unlink()
            except Exception:
                pass


def detect_family(sess):
    inputs = sess.get_inputs()
    if not inputs:
        raise RuntimeError("ONNX 模型没有任何输入张量")
    main_in = None
    for i in inputs:
        if len(list(i.shape)) in (3, 4):
            main_in = i
            break
    if main_in is None:
        main_in = inputs[0]
    sh = list(main_in.shape)
    return ("mdx", main_in.name) if len(sh) == 4 else ("waveform", main_in.name)


def stft_pack(mix_ch_first, n_fft, hop, dim_f):
    import torch
    b, c, t = mix_ch_first.shape
    win = torch.hann_window(n_fft, periodic=True, device=mix_ch_first.device, dtype=torch.float32)
    s = torch.stft(mix_ch_first.reshape(b * c, t), n_fft=n_fft, hop_length=hop, window=win, center=True, return_complex=True)
    re = s.real.reshape(b, c, s.shape[1], s.shape[2])
    im = s.imag.reshape(b, c, s.shape[1], s.shape[2])
    return torch.stack([re, im], dim=2).reshape(b, c * 2, s.shape[1], s.shape[2])[..., :dim_f, :]


def istft_unpack(spec_pred, n_fft, hop, dim_f):
    import torch
    if not torch.is_tensor(spec_pred):
        spec_pred = torch.tensor(np.asarray(spec_pred), dtype=torch.float32)
    b, c2, f, t = spec_pred.shape
    n_bins = n_fft // 2 + 1
    if f < n_bins:
        pad = torch.zeros((b, c2, n_bins - f, t), dtype=spec_pred.dtype, device=spec_pred.device)
        spec_pred = torch.cat([spec_pred, pad], dim=2)
    spec_pred = spec_pred[..., :n_bins, :]
    resh = spec_pred.reshape(b, c2 // 2, 2, n_bins, t)
    comp_flat = torch.complex(resh[:, :, 0], resh[:, :, 1]).reshape(b * (c2 // 2), n_bins, t)
    win = torch.hann_window(n_fft, periodic=True, device=spec_pred.device, dtype=torch.float32)
    out = torch.istft(comp_flat, n_fft=n_fft, hop_length=hop, window=win, center=True, return_complex=False)
    return out.reshape(b, c2 // 2, -1).detach().cpu().numpy()


def separate_mdx(sess, input_name, mix, args, cfg, scratch_dir):
    inp_list = sess.get_inputs()
    inp = [i for i in inp_list if i.name == input_name][0] if input_name in [i.name for i in inp_list] else inp_list[0]
    sh = list(inp.shape)
    dim_f = int(sh[2]) if len(sh) > 2 and isinstance(sh[2], int) and sh[2] > 16 else int(_cfg_get(cfg, "dim_f", "mdx_dim_f_set", default=2048) or 2048)
    dim_t = int(sh[3]) if len(sh) > 3 and isinstance(sh[3], int) and sh[3] > 0 else int(_cfg_get(cfg, "dim_t", "segment_size", "mdx_dim_t_set", default=256) or 256)
    if not isinstance(sh[3], int) and "dim_t" not in cfg and "segment_size" not in cfg and "mdx_dim_t_set" in cfg:
        val = int(cfg["mdx_dim_t_set"])
        dim_t = (2 ** val) if val < 16 else val
    n_fft = int(args.n_fft or _cfg_get(cfg, "n_fft", "mdx_n_fft_scale_set", default=0) or 0)
    if n_fft <= 0 or (n_fft // 2 + 1) < dim_f:
        n_fft = dim_f * 2
    hop = int(args.hop_size or _cfg_get(cfg, "hop_length", "hop_size", default=1024) or 1024)
    compensate = float(args.compensate if args.compensate != 1.035 else (_cfg_get(cfg, "compensate", default=1.035) or 1.035))
    overlap = min(max(float(_cfg_get(cfg, "overlap", default=args.overlap) or args.overlap), 0.0), 0.95)

    chunk_size = hop * (dim_t - 1)
    trim = n_fft // 2
    gen_size = max(hop, chunk_size - 2 * trim)
    print(f"[ONNX分离] MDX 参数：dim_f={dim_f}, dim_t={dim_t}, n_fft={n_fft}, hop={hop}, overlap={overlap}, compensate={compensate}", flush=True)

    mix_t = np.ascontiguousarray(mix, dtype=np.float32)
    n_sample = mix_t.shape[1]
    pad = gen_size + trim - (n_sample % gen_size)
    total_len = trim + n_sample + max(pad, 1) + trim
    # Disk-backed memmap accumulators (not heap RAM)
    mm_res_p = Path(scratch_dir) / f".mdx_res_{os.getpid()}.dat"
    mm_div_p = Path(scratch_dir) / f".mdx_div_{os.getpid()}.dat"
    result = np.memmap(str(mm_res_p), dtype="float32", mode="w+", shape=(2, total_len))
    divider = np.memmap(str(mm_div_p), dtype="float32", mode="w+", shape=(2, total_len))
    result[:] = 0
    divider[:] = 0
    mixture = np.concatenate((
        np.zeros((2, trim), dtype=np.float32), mix_t,
        np.zeros((2, max(pad, 1)), dtype=np.float32), np.zeros((2, trim), dtype=np.float32),
    ), axis=1)
    step = max(1, int((1.0 - overlap) * chunk_size))
    starts = list(range(0, max(1, mixture.shape[-1] - chunk_size + 1), step))
    last_start = max(0, mixture.shape[-1] - chunk_size)
    if not starts or starts[-1] < last_start:
        starts.append(last_start)
    total = len(starts)
    win_full = np.hanning(chunk_size).astype(np.float32) if overlap != 0 else np.ones(chunk_size, dtype=np.float32)
    for idx, st in enumerate(starts):
        end = min(st + chunk_size, mixture.shape[-1])
        cur_len = end - st
        chunk = np.zeros((2, chunk_size), dtype=np.float32)
        chunk[:, :cur_len] = mixture[:, st:end]
        import torch
        spek_np = stft_pack(torch.from_numpy(chunk).unsqueeze(0), n_fft, hop, dim_f).numpy()
        if spek_np.shape[2] >= 3:
            spek_np[:, :, :3, :] = 0.0
        pred = sess.run(None, {input_name: spek_np.astype(np.float32)})[0]
        wav = istft_unpack(pred, n_fft, hop, dim_f)[0]
        if wav.shape[1] < chunk_size:
            wpad = np.zeros((2, chunk_size), dtype=np.float32)
            wpad[:, :wav.shape[1]] = wav
            wav = wpad
        w = win_full[:cur_len]
        result[:, st:end] += wav[:, :cur_len] * w[None, :]
        divider[:, st:end] += w[None, :]
        if (idx + 1) % 20 == 0 or idx == total - 1:
            print(f"[ONNX分离] 进度 {idx + 1}/{total} 块", flush=True)
    divider[:] = np.maximum(divider, 1e-8)
    result.flush(); divider.flush()
    # Stream output slices to memmap-backed primary/residual buffers so original mix is not duplicated
    prim_mm_p = Path(scratch_dir) / f".mdx_prim_{os.getpid()}.dat"
    primary_mm = np.memmap(str(prim_mm_p), dtype="float32", mode="w+", shape=(2, n_sample))
    for s in range(0, n_sample, 441000):
        e = min(n_sample, s + 441000)
        primary_mm[:, s:e] = result[:, s + trim:e + trim] / divider[:, s + trim:e + trim]
    primary_mm.flush()
    # Clean scratch accumulators (close via del first)
    del result, divider
    gc.collect()
    for fp in (mm_res_p, mm_div_p):
        try: fp.unlink()
        except Exception: pass
    return primary_mm, mix_t, compensate, (mm_res_p, prim_mm_p)


def _to_ch_first(arr, target_len):
    a = np.asarray(arr, dtype=np.float32)
    while a.ndim > 3:
        a = a[0]
    if a.ndim == 3:
        a = a[0]
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[0] > 4 and a.shape[1] <= 4:
        a = a.T
    return np.ascontiguousarray(a, dtype=np.float32)


def _extract_stems_from_outputs(outs, target_len):
    if len(outs) >= 2:
        return [_to_ch_first(o, target_len) for o in outs[:16]]
    arr = np.asarray(outs[0])
    if arr.ndim == 4:
        if arr.shape[1] <= 16 and arr.shape[2] in (1, 2):  # [1, S, C, L]
            return [arr[0, i] for i in range(arr.shape[1])]
        if arr.shape[1] in (1, 2) and arr.shape[2] <= 16:  # [1, C, S, L]
            return [arr[0, :, i, :] for i in range(arr.shape[2])]
    return [_to_ch_first(outs[0], target_len)]


def _match_len(arr, target_len):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape[-1] > target_len:
        return arr[..., :target_len]
    if arr.shape[-1] < target_len:
        pad_w = [(0, 0)] * (arr.ndim - 1) + [(0, target_len - arr.shape[-1])]
        return np.pad(arr, pad_w)
    return arr


def separate_waveform(sess, input_name, stream, args, cfg, scratch_dir, sr_used):
    inp_list = sess.get_inputs()
    inp = [i for i in inp_list if i.name == input_name][0] if input_name else inp_list[0]
    sh = list(inp.shape)
    is_mono = len(sh) == 3 and sh[1] == 1
    is_static_len = len(sh) >= 3 and isinstance(sh[-1], int) and int(sh[-1]) > 1024
    seg_sec = float(args.seg_sec or 0.0)
    if is_static_len:
        chunk_len = int(sh[-1])
        if seg_sec > 0 and abs(seg_sec * sr_used - chunk_len) > sr_used * 0.25:
            print(f"[ONNX分离] 该模型输入长度固定为 {chunk_len} 样本（约 {chunk_len/sr_used:.1f} 秒），单次图长度由模型锁定；已启用关闭内存计划+顺序执行+禁用图融合的低内存模式降低峰值。", flush=True)
    else:
        chunk_len = int(seg_sec * sr_used) if seg_sec > 0 else int(4.0 * sr_used)
        chunk_len = max(16384, chunk_len)
        print(f"[ONNX分离] 动态输入模型按 {chunk_len/sr_used:.2f} 秒分段（{chunk_len} 样本/段）逐段推理", flush=True)

    overlap = min(max(float(args.overlap if args.overlap is not None else 0.25), 0.0), 0.85)
    # Avoid tiny/negative step
    step = max(1024, int(chunk_len * (1.0 - overlap)))
    n_total = int(stream.total)
    win1d = np.maximum(np.hanning(chunk_len).astype(np.float32), 1e-4) if overlap != 0 else np.ones(chunk_len, dtype=np.float32)

    stems_mm = None
    div_path = Path(scratch_dir) / f".wf_div_{os.getpid()}.dat"
    div_mm = np.memmap(str(div_path), dtype="float32", mode="w+", shape=(n_total,))
    div_mm[:] = 0
    stems_path = Path(scratch_dir) / f".wf_stems_{os.getpid()}.dat"
    num_stems = None
    out_names = [o.name for o in sess.get_outputs()]
    starts = list(range(0, max(1, n_total), step))
    # Ensure final tail block reaches exact end
    if starts and starts[-1] + chunk_len < n_total and starts[-1] != (n_total - step if n_total > step else 0):
        last_s = max(0, n_total - chunk_len)
        if last_s > starts[-1]:
            starts.append(last_s)
    total = len(starts)
    print(f"[ONNX分离] 共 {n_total/sr_used:.1f} 秒，将分 {total} 段顺序处理", flush=True)

    for idx, st in enumerate(starts):
        cur = min(chunk_len, n_total - st)
        part = stream.read_block(st, chunk_len)  # already zero-padded to chunk_len
        if is_mono or len(sh) == 2:
            mono1 = ((part[0] + part[1]) * 0.5).astype(np.float32)
            feed_arr = mono1[None, None, :] if is_mono else mono1[None, :]
        else:
            feed_arr = part[None, ...].astype(np.float32)
        outs = sess.run(out_names, {input_name: feed_arr})
        parsed = _extract_stems_from_outputs(outs, chunk_len)
        del outs
        if num_stems is None:
            num_stems = len(parsed)
            stems_mm = np.memmap(str(stems_path), dtype="float32", mode="w+", shape=(num_stems, 2, n_total))
            stems_mm[:] = 0
            print(f"[ONNX分离] 模型输出 {num_stems} 路音轨（磁盘映射流式累加）", flush=True)
        for s_i in range(num_stems):
            st_wav = parsed[min(s_i, len(parsed) - 1)]
            if st_wav.shape[0] == 1 and not is_mono:
                st_wav = np.concatenate([st_wav, st_wav], axis=0)
            if st_wav.shape[0] > 2:
                st_wav = st_wav[:2]
            seg = _match_len(st_wav, cur)[:, :cur]
            stems_mm[s_i, :, st:st + cur] += seg * win1d[None, :cur]
        div_mm[st:st + cur] += win1d[:cur]
        del parsed
        # Print progress every chunk (or every 2 for very long runs) so UI status updates live
        if idx % 2 == 0 or idx == total - 1:
            print(f"[ONNX分离] 进度 {idx + 1}/{total} 段", flush=True)
        if (idx + 1) % 15 == 0:
            stems_mm.flush()
            div_mm.flush()

    for s in range(0, n_total, 441000):
        e = min(n_total, s + 441000)
        d = np.maximum(np.asarray(div_mm[s:e]), 1e-6)
        for s_i in range(num_stems):
            stems_mm[s_i, :, s:e] /= d[None, :]
    stems_mm.flush()
    div_mm.flush()
    print(f"[ONNX分离] 全部分段推理完成，当前进程 RSS 约 {_rss_mb():.0f} MB（不含后续编码峰值）", flush=True)
    del div_mm
    gc.collect()
    try: div_path.unlink()
    except Exception: pass
    return stems_mm, stems_path


def stem_label_cn(stem, idx, total_count):
    s = str(stem).lower().strip()
    table = {
        "vocals": "人声", "vocal": "人声", "voice": "人声", "voices": "人声",
        "instrumental": "伴奏", "accompaniment": "伴奏", "no_vocals": "伴奏", "inst": "伴奏",
        "other": "其他", "other_instruments": "其他",
        "drums": "鼓组", "drum": "鼓组", "percussion": "打击乐",
        "bass": "贝斯", "bass_only": "贝斯",
        "guitar": "吉他", "guitars": "吉他", "piano": "钢琴", "keys": "键盘",
        "strings": "弦乐", "synth": "合成器", "reverb": "混响", "main_output": "主输出音轨",
    }
    if s in table:
        return table[s]
    for k, v in table.items():
        if k in s and len(k) >= 4:
            return v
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
    ap.add_argument("--seg-sec", type=float, default=2.0)
    ap.add_argument("--graph-opt", default="off", choices=["off", "basic", "all"])
    ap.add_argument("--low-mem", type=int, default=1)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("RVC_CPU_THREADS", "4")))
    ap.add_argument("--result-json", required=True)
    args = ap.parse_args()

    th = max(1, min(64, int(args.threads)))
    os.environ["OMP_NUM_THREADS"] = str(th)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MALLOC_ARENA_MAX"] = "2"
    try:
        import torch
        torch.set_num_threads(th)
    except Exception:
        pass

    onnx_p = Path(args.onnx)
    if not onnx_p.is_file():
        raise FileNotFoundError(f"ONNX 分离模型不存在：{onnx_p}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_sidecar_config(args.onnx, args.config)
    sr = int(_cfg_get(cfg, "sample_rate", "sr", default=44100) or 44100)
    sess = create_session(args.onnx, th, graph_opt=args.graph_opt, low_mem=(int(args.low_mem) != 0))
    family = args.family
    in_name = sess.get_inputs()[0].name
    if family == "auto":
        family, in_name = detect_family(sess)
    else:
        for cand in sess.get_inputs():
            if family == "mdx" and len(cand.shape) == 4:
                in_name = cand.name
                break
            if family == "waveform" and len(cand.shape) in (2, 3):
                in_name = cand.name
                break
    print(f"[ONNX分离] 加载模型：{onnx_p.name} | family={family} | 输入={in_name} shape={sess.get_inputs()[0].shape}", flush=True)

    sr_used = sr
    mix = None
    stream = None
    items = []
    scratch_to_clean = []
    mm_to_release = []

    try:
        if family == "mdx":
            mix, sr_used = load_audio_stereo(args.input, sr)
            print(f"[ONNX分离] 音频读取完成：{mix.shape[1] / sr_used:.1f} 秒 @ {sr_used} Hz", flush=True)
            primary_mm, mix_t, compensate, mdx_scratch = separate_mdx(sess, in_name, mix, args, cfg, str(out_dir))
            mm_to_release.append(primary_mm)
            # Residual written streaming without materializing full residual in RAM:
            # primary*compensate subtracted block-by-block into residual temp memmap
            resid_mm_p = out_dir / f".mdx_resid_{os.getpid()}.dat"
            resid_mm = np.memmap(str(resid_mm_p), dtype="float32", mode="w+", shape=primary_mm.shape)
            mm_to_release.append(resid_mm)
            n_sample = primary_mm.shape[1]
            for s in range(0, n_sample, 441000):
                e = min(n_sample, s + 441000)
                resid_mm[:, s:e] = mix_t[:, s:e] - primary_mm[:, s:e] * compensate
            resid_mm.flush()
            del mix_t, mix
            gc.collect()

            l = onnx_p.name.lower()
            role = args.primary
            if role == "auto":
                role = "instrumental" if ("inst" in l or "伴奏" in l) else "vocals"
            if role == "instrumental":
                ordered = [("伴奏", primary_mm, "伴奏（主输出）"), ("人声", resid_mm, "人声（残差）")]
            else:
                ordered = [("人声", primary_mm, "人声（主输出）"), ("伴奏", resid_mm, "伴奏（残差）")]
            for _, arr, lbl in ordered:
                fname = f"{args.name_prefix}_{lbl.replace('（', '_').replace('）', '')}.{args.format}"
                final_p = write_track(out_dir / fname, arr, sr_used, args.format)
                items.append({"stem": lbl, "label": lbl, "fileName": fname, "size": final_p.stat().st_size})
                print(f"[ONNX分离] 已保存：{fname}（{final_p.stat().st_size/1048576:.1f} MB）", flush=True)
            scratch_to_clean += [resid_mm_p, out_dir / f".mdx_prim_{os.getpid()}.dat"]
            scratch_to_clean.append(Path(str(mdx_scratch[1])))
        else:
            stream = AudioStream(args.input, sr, str(out_dir))
            print(f"[ONNX分离] 音频流式读取就绪：{stream.total / sr_used:.1f} 秒 @ {sr_used} Hz（不整曲载入内存）", flush=True)
            stems_mm, stems_path = separate_waveform(sess, in_name, stream, args, cfg, str(out_dir), sr_used)
            mm_to_release.append(stems_mm)
            n_stems = stems_mm.shape[0]
            # Determine stem keys
            stems_cfg = _cfg_get(cfg, "stems", "instruments", "sources", default=None)
            if isinstance(stems_cfg, (list, tuple)) and len(stems_cfg) >= n_stems:
                keys = [str(x) for x in stems_cfg[:n_stems]]
            elif n_stems == 4:
                keys = list(DEFAULT_4STEM_KEYS)
                print("[ONNX分离] 4 分轨模型默认按官方 Demucs 顺序贴标签：[鼓组, 贝斯, 其他, 人声]（如与模型实际顺序不符可放同名 yaml/json 指定 stems 列表）", flush=True)
            elif n_stems == 2:
                keys = ["vocals", "instrumental"]
            elif n_stems == 1:
                keys = ["main_output"]
            else:
                keys = [f"stem{i}" for i in range(n_stems)]
            labels = [stem_label_cn(keys[i], i, n_stems) for i in range(n_stems)]

            # Build ordered plan of (label, kind, ref):
            # kind 'mm': single stem index; kind 'sum': list of stem indices to sum into accompaniment
            plan = []
            if n_stems == 4:
                voc_idx = [i for i, k in enumerate(keys) if str(k).lower().startswith("voc")]
                non_voc = [i for i in range(n_stems) if i not in voc_idx]
                vi = voc_idx[0] if voc_idx else n_stems - 1
                plan.append((labels[vi], "mm", vi))
                plan.append(("伴奏（非人声合并）", "sum", non_voc if non_voc else [0, 1, 2]))
                for i in range(n_stems):
                    if i != vi:
                        plan.append((labels[i], "mm", i))
            elif n_stems == 1:
                # Single-stem waveform model: write stem + complementary residual (mix - stem) block by block
                l1 = labels[0] if labels[0] else "主输出"
                f1 = f"{args.name_prefix}_{l1}.{args.format}"
                f2 = f"{args.name_prefix}_伴奏（残差）.{args.format}"
                p1 = write_track(out_dir / f1, stems_mm[0], sr_used, args.format)
                items.append({"stem": l1, "label": l1, "fileName": f1, "size": p1.stat().st_size})
                # Stream residual via temporary memmap
                rmm_p = out_dir / f".wf_resid_{os.getpid()}.dat"
                rmm = np.memmap(str(rmm_p), dtype="float32", mode="w+", shape=(2, stems_mm.shape[2]))
                ns = stems_mm.shape[2]
                for bs in range(0, ns, 441000):
                    be = min(ns, bs + 441000)
                    mblk = stream.read_block(bs, be - bs)
                    rmm[:, bs:be] = mblk - np.asarray(stems_mm[0][:, bs:be], dtype=np.float32)
                rmm.flush()
                p2 = write_track(out_dir / f2, rmm, sr_used, args.format)
                items.append({"stem": "伴奏", "label": "伴奏（残差）", "fileName": f2, "size": p2.stat().st_size})
                del rmm
                rmm_p.unlink()
                print(f"[ONNX分离] 已保存：{f1}, {f2}", flush=True)
                scratch_to_clean.append(stems_path)
                # Mark handled via flag by wrapping normal loop in if False style — simpler: use flag below
                handled_single = True
            else:
                order = list(range(n_stems))
                # Put vocals first if labelled vocals
                order.sort(key=lambda i: 0 if str(keys[i]).lower().startswith("voc") else 1)
                for i in order:
                    plan.append((labels[i], "mm", i))

            used_names = set()
            for lbl, kind, ref in (plan if n_stems != 1 else []):
                uniq = lbl
                k = 2
                while uniq in used_names:
                    uniq = f"{lbl}_{k}"; k += 1
                used_names.add(uniq)
                safe_lbl = uniq.replace("/", "_").replace(" ", "")
                fname = f"{args.name_prefix}_{safe_lbl}.{args.format}"
                if kind == "mm":
                    final_p = write_track(out_dir / fname, stems_mm[ref], sr_used, args.format)
                else:
                    final_p = write_sum_track(out_dir / fname, stems_mm, ref, sr_used, args.format)
                items.append({"stem": lbl, "label": lbl, "fileName": fname, "size": final_p.stat().st_size})
                print(f"[ONNX分离] 已保存：{fname}（{final_p.stat().st_size/1048576:.1f} MB）", flush=True)
            del stems_mm
            mm_to_release.clear()
            scratch_to_clean.append(stems_path)
    finally:
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass
        gc.collect()
        for p in scratch_to_clean:
            try:
                if p and Path(p).exists():
                    Path(p).unlink()
            except Exception as e:
                print(f"[ONNX分离] 临时映射文件清理跳过：{e}", flush=True)

    Path(args.result_json).write_text(json.dumps({"engine": "onnx", "family": family, "tracks": items}, ensure_ascii=False), encoding="utf-8")
    print("[ONNX分离] 全部音轨保存完成（临时内存映射文件已自动清理）。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
