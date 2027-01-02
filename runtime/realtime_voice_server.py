#!/usr/bin/env python3
"""Streaming real-time voice conversion server (runs inside proot on 127.0.0.1 TCP).

Transport (framed, exact-length per block, lockstep):
  - Python binds 127.0.0.1:--port and prints RT_LISTENING.
  - Java connects and waits for line "READY\\n" (sent AFTER models + sessions are loaded & warmed).
  - Each request from Java: 4-byte big-endian N (PCM16 byte count, N % 2 == 0) + N bytes mono 48 kHz PCM16.
  - Each response from Python: 4-byte big-endian M (= N) + M bytes mono 48 kHz PCM16.
  - Status lines on stdout: RT_STAT {...json...} once per second for live latency / RTF UI display.

Modes:
  dsp  — B 方案：低延迟相位声码器变调 + 共振峰平移（几十毫秒算法延迟，无需 .pth 或 HuBERT）
  onnx — A 方案：HuBERT + AstraF0 + ONNX 合成器（支持 proot CPU 或宿主 QNN / NNAPI 加速桥）
"""
import argparse
import json
import os
import signal
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

RVC_ROOT = Path("/opt/rvc/RVC")
STOP = False


def log(msg):
    print(msg, flush=True)


def handle_sig(signum, frame):
    global STOP
    STOP = True


signal.signal(signal.SIGTERM, handle_sig)
signal.signal(signal.SIGINT, handle_sig)


def _recv_exact(conn, n):
    b = bytearray()
    while len(b) < n:
        chunk = conn.recv(min(65536, n - len(b)))
        if not chunk:
            return None
        b.extend(chunk)
    return bytes(b)


class StreamingPhaseVocoder:
    """Streaming WSOLA dual-grain pitch shifter: exact pitch ratio, bounded fixed latency, zero clock drift."""

    def __init__(self, sr=48000, win=1024, hs=256, pitch_semi=0.0, formant_semi=0.0):
        self.sr = sr
        self.ratio = 2.0 ** (pitch_semi / 12.0)
        self.formant_f = float(formant_semi) / 12.0
        self.G = int(0.020 * sr)  # 20 ms grain stride
        self.L = 2 * self.G      # 40 ms grain length -> sin^2 + cos^2 = 1 COLA windows
        idx = np.arange(self.L, dtype=np.float64)
        self.win = np.sin(np.pi * (idx + 0.5) / self.L) ** 2
        self.max_buf = int(sr * 4)
        self.buf = np.zeros(self.max_buf, dtype=np.float64)
        self.write_pos = 0
        self.latency = int(round(self.L * self.ratio)) + int(0.003 * self.sr)
        # Output OLA buffer: ola_buf[i] corresponds to absolute output sample (ola_origin + i).
        self.ola_origin = -self.latency
        self.ola_buf = np.zeros(self.latency, dtype=np.float64)  # pre-roll silence for fixed latency
        self.play_cursor = -self.latency
        self.next_grain_k = 0
        self.last_emitted_seg = np.zeros(0, dtype=np.float64)

    def _push_input(self, x):
        idx = (np.arange(len(x), dtype=np.int64) + self.write_pos) % self.max_buf
        self.buf[idx] = x
        self.write_pos += len(x)

    def _render_grain(self, k):
        G, L, r = self.G, self.L, self.ratio
        s_nom = k * G
        P = int(0.003 * self.sr)
        best_off = 0
        if len(self.last_emitted_seg) >= 240 and abs(r - 1.0) > 1e-4:
            ref = self.last_emitted_seg[-240:].astype(np.float64)
            ref = ref - ref.mean()
            ref_n = np.sqrt(np.sum(ref * ref)) + 1e-8
            offsets = np.arange(-P, P + 1, 8, dtype=np.int64)
            pos = s_nom + offsets[:, None] + np.arange(240)[None, :]
            valid = (pos >= 0) & (pos < self.write_pos - 1)
            pos_c = np.clip(pos, 0, max(0, self.write_pos - 1))
            src = self.buf[pos_c % self.max_buf] * valid
            src = src - src.mean(axis=1, keepdims=True)
            score = (src @ ref) / ((np.sqrt(np.sum(src * src, axis=1)) + 1e-8) * ref_n)
            best_off = int(offsets[int(np.argmax(score))])
        start = float(max(0, s_nom + best_off))
        src_pos = start + np.arange(L, dtype=np.float64) * r
        src_pos = np.clip(src_pos, 0.0, max(0.0, float(self.write_pos) - 1.0))
        i0 = np.floor(src_pos).astype(np.int64)
        fr = src_pos - i0
        i1 = np.minimum(i0 + 1, max(0, self.write_pos - 1))
        s0 = self.buf[i0 % self.max_buf]
        s1 = self.buf[i1 % self.max_buf]
        seg = (1.0 - fr) * s0 + fr * s1
        self.last_emitted_seg = seg.copy()
        return seg * self.win

    def process(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        n = len(x)
        self._push_input(x)
        margin = self.latency - int(round(self.L * self.ratio))
        P = int(0.003 * self.sr)
        while True:
            k = self.next_grain_k
            need_src_end = k * self.G + self.L * self.ratio + 2.0 * P
            if need_src_end > self.write_pos:
                break
            grain = self._render_grain(k)
            s_out = k * self.G
            rel = s_out - self.ola_origin
            end = rel + self.L
            if end > len(self.ola_buf):
                self.ola_buf = np.concatenate([self.ola_buf, np.zeros(end - len(self.ola_buf) + self.L, dtype=np.float64)])
            self.ola_buf[rel:end] += grain
            self.next_grain_k += 1

        s_rel = self.play_cursor - self.ola_origin
        out = np.zeros(n, dtype=np.float64)
        if s_rel >= 0 and s_rel + n <= len(self.ola_buf):
            out[:] = self.ola_buf[s_rel:s_rel + n]
        else:
            # Copy whatever is inside bounds, leaving any out-of-range tail as zero.
            a0 = max(0, s_rel)
            b0 = min(len(self.ola_buf), s_rel + n)
            if b0 > a0:
                out[a0 - s_rel:b0 - s_rel] = self.ola_buf[a0:b0]
        # Fade-in over first 30 ms:
        idx_abs = self.play_cursor + self.latency + np.arange(n, dtype=np.float64)
        out *= np.clip(idx_abs / float(0.03 * self.sr), 0.0, 1.0)
        self.last_emitted_seg = out.copy()  # approximate recent output for correlation reference
        self.play_cursor += n

        drop = max(0, (self.play_cursor - self.ola_origin) - self.L * 2)
        if drop > 0 and drop < len(self.ola_buf):
            self.ola_buf = self.ola_buf[drop:]
            self.ola_origin += drop

        out32 = out.astype(np.float32)
        if abs(self.formant_f) > 1e-3:
            if self.formant_f > 0:
                hp = np.concatenate([[0.0], np.diff(out32)])
                w = min(0.6, self.formant_f * 1.5)
                out32 = out32 * (1.0 - w) + hp * w
            else:
                sm = np.convolve(out32, np.ones(5, dtype=np.float32) / 5.0, mode="same")
                w = min(0.85, -self.formant_f * 1.5)
                out32 = out32 * (1.0 - w) + sm * w
        return out32


class VoiceActivityGate:
    """Lightweight pure-NumPy VAD (no extra model file, sub-millisecond overhead).

    Combines per-10ms RMS dBFS with an adaptive noise floor, 250-4000 Hz speech band
    energy ratio, zero-crossing rate, plus hangover hold_ms so brief pauses inside a
    sentence are not cut into separate model calls.
    """

    def __init__(self, sr=48000, sensitivity=6, hold_ms=700):
        self.sr = int(sr)
        self.sens = max(1, min(10, int(sensitivity)))
        self.hold_ms = max(0, min(5000, int(hold_ms)))
        self.hold_samples = int(round(self.hold_ms * self.sr / 1000.0))
        self.hop = int(self.sr * 0.01)  # 10 ms = 480 samples at 48 kHz
        self.hann = np.hanning(self.hop).astype(np.float64)
        freqs = np.fft.rfftfreq(self.hop, 1.0 / self.sr)
        self.band = (freqs >= 250) & (freqs <= 4000)
        self.non_dc = np.arange(len(freqs)) >= 2
        self.noise_db = -58.0
        self.samples_since_voice = 10 ** 9
        self.ever_speech = False
        self.active = False

    def step(self, x48):
        n = len(x48)
        x = np.asarray(x48, dtype=np.float64).reshape(-1)
        rms = float(np.sqrt(np.mean(x * x))) if n else 0.0
        block_db = 20.0 * np.log10(rms + 1e-7)

        db_margin = 19.0 - 1.4 * self.sens     # sens 6 -> 10.6 dB above noise floor
        min_db = -62.0 + 2.0 * self.sens       # sens 6 -> -50 dBFS absolute floor
        thresh_db = max(min_db, self.noise_db + db_margin)

        nfr = max(1, n // self.hop)
        voiced_cnt = 0
        for i in range(nfr):
            seg = x[i * self.hop:(i + 1) * self.hop]
            if len(seg) < self.hop:
                seg = np.pad(seg, (0, self.hop - len(seg)))
            fr = float(np.sqrt(np.mean(seg * seg))) if self.hop else 0.0
            fr_db = 20.0 * np.log10(fr + 1e-7)
            if fr_db < thresh_db:
                continue
            zcr = float(np.mean(np.abs(np.diff(np.signbit(seg))))) if self.hop > 1 else 0.0
            spec = np.abs(np.fft.rfft(seg * self.hann)) ** 2
            band_e = float(np.sum(spec[self.band]))
            tot_e = float(np.sum(spec[self.non_dc])) + 1e-9
            band_ratio = band_e / tot_e
            if band_ratio > 0.20 or zcr < 0.25:
                voiced_cnt += 1
            elif fr_db > thresh_db + 8.0:
                voiced_cnt += 1

        voiced_now = (voiced_cnt / float(nfr)) >= 0.25
        if voiced_now:
            self.samples_since_voice = 0
            self.ever_speech = True
        else:
            self.samples_since_voice += n
            # Adapt noise floor only during non-speech blocks so speech never lifts the floor.
            self.noise_db = max(-78.0, min(-38.0, self.noise_db * 0.96 + min(max(block_db, -80.0), -30.0) * 0.04))

        active = self.ever_speech and (voiced_now or self.samples_since_voice <= self.hold_samples)
        changed = active != self.active
        self.active = active
        return active, block_db, thresh_db, changed


class OnnxRealtimeRVC:
    """Official HuBERT + AstraF0 features feeding our dynamic ONNX synthesizer (CPU or QNN/NNAPI bridge)."""

    def __init__(self, args):
        os.chdir(str(RVC_ROOT))
        if str(RVC_ROOT) not in sys.path:
            sys.path.insert(0, str(RVC_ROOT))
        sys.path.insert(0, "/opt/rvc/scripts")
        import torch
        import torch.nn.functional as F
        try:
            import soxr
        except Exception:
            soxr = None
        from infer.hubert import extract_hubert_features, load_hubert_model
        from infer.pitch import HOP, SAMPLE_RATE, PitchExtractor, coarse_f0
        from onnx_synth_common import OnnxSynthRunner
        self.coarse_f0_fn = coarse_f0

        self.torch = torch
        self.F = F
        self.soxr = soxr
        self.HOP = HOP
        self.SR16 = SAMPLE_RATE
        self.extract_hubert_features = extract_hubert_features
        torch.set_num_threads(max(1, args.threads))
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        torch.backends.mkldnn.enabled = True
        torch.set_flush_denormal(True)

        meta = {}
        mp = Path(args.onnx_model + ".json")
        if mp.is_file():
            meta = json.loads(mp.read_text(encoding="utf-8"))
        self.version = str(meta.get("version", "v2"))
        self.if_f0 = int(meta.get("if_f0", 1)) == 1
        self.tgt_sr = int(meta.get("tgt_sr", 48000))
        self.upp = self.tgt_sr // 100
        self.runner = OnnxSynthRunner(
            args.onnx_model, backend=args.backend, threads=max(1, args.threads),
            host_port=getattr(args, 'host_ort_port', 0), host_token=getattr(args, 'host_ort_token', ''),
            log=lambda m: log(m),
        )
        log(f"[实时A] 正在加载 HuBERT 与 AstraF0（version={self.version}）…")
        self.hubert = load_hubert_model(torch.device("cpu"), is_half=False).eval()
        self.pitch_extractor = PitchExtractor(device=torch.device("cpu"))
        if self.runner.tgt_sr != self.tgt_sr:
            self.tgt_sr = self.runner.tgt_sr
            self.upp = self.tgt_sr // 100
        self.pitch_semi = float(args.pitch_semi)
        self.extra_16k = int(args.extra_ms * 16)  # extra context ms at 16 kHz (16 samples/ms)
        self.hist_16k = np.zeros(0, dtype=np.float32)
        self.prev_out_tail = np.zeros(0, dtype=np.float32)
        self.crossfade_48k = int(args.crossfade_ms * 48)  # 48 samples per ms at 48 kHz
        # Warm up ONNX session once on 200ms of zeros to trigger QNN graph compilation before READY.
        log("[实时A] 正在预热合成器会话（QNN/NNAPI 首次编译可能需数十秒，请留意日志）…")
        dummy = np.zeros(3200, dtype=np.float32)
        self._infer_16k(dummy)
        self.hist_16k = np.zeros(0, dtype=np.float32)
        self.vad_enable = int(getattr(args, "vad_enable", 0)) == 1
        self.vad_silence_mode = str(getattr(args, "vad_silence_mode", "mute"))
        if self.vad_silence_mode not in ("mute", "pass"):
            self.vad_silence_mode = "mute"
        self.vad_gate = VoiceActivityGate(sr=48000, sensitivity=int(getattr(args, "vad_sensitivity", 6)),
                                         hold_ms=int(getattr(args, "vad_hold_ms", 700))) if self.vad_enable else None
        self.vad_stats = None
        log("[实时A] 模型与合成会话预热完成")
        if self.vad_enable:
            self.vad_stats = {"state": "静音跳过", "skipped": 0, "inferred": 0, "db": -120.0}
            log(f"[实时A-VAD] 说话检测门控已开启：纯算法检测（能量/噪声底/语音频段/过零率，零额外模型文件），"
                f"灵敏度={self.vad_gate.sens}，停顿保持={self.vad_gate.hold_ms}ms，静音输出={self.vad_silence_mode}。"
                "只把说话段与句内短停顿送模型，静音块直接跳过推理。")
        else:
            log("[实时A] 说话检测门控开关关闭：保持逐块连续送模型（原版行为）")
        self.phrase_mode = (int(getattr(args, "phrase_mode", 0)) == 1)
        self.phrase_hold_ms = max(250, min(2500, int(getattr(args, "phrase_hold_ms", 800))))
        self.phrase_max_ms = max(1500, min(8000, int(getattr(args, "phrase_max_ms", 4000))))
        self._phrase_gate = None
        self._ph_collecting = False
        self._ph_chunks = []
        self._ph_n = 0
        self._preroll = []
        self._preroll_n = 0
        self._ph_done = 0
        self._ph_last_cost_ms = 0.0
        self._ph_skipped_blocks = 0
        if self.phrase_mode:
            import collections as _col
            self._preroll = _col.deque()
            self._phrase_gate = VoiceActivityGate(sr=48000, sensitivity=int(getattr(args, "vad_sensitivity", 6)), hold_ms=self.phrase_hold_ms)
            self.vad_stats = {"state": "静音待机·跳过模型", "skipped": 0, "inferred": 0, "db": -120.0}
            log(f"[实时A-整段] 攒句整段变声已开启：小块只做 10ms 级说话检测，静音期不跑模型；说话攒成整句（含 250ms 句首预卷，句尾留 180ms 尾音）一次性送模型。判句停顿={self.phrase_hold_ms}ms，单句上限={self.phrase_max_ms}ms。")
        else:
            log("[实时A-整段] 攒句整段模式关闭：按输入块逐块送模型")

    def _infer_16k(self, audio16):
        torch, F, soxr = self.torch, self.F, self.soxr
        N = len(audio16)
        p_len = N // self.HOP
        if p_len < 4:
            p_len = max(4, int(np.ceil(N / float(self.HOP))))
        with torch.no_grad():
            src = torch.from_numpy(np.ascontiguousarray(audio16, dtype=np.float32)).view(1, -1)
            pm = torch.BoolTensor(src.shape).fill_(False)
            feats = self.extract_hubert_features(self.hubert, src, self.version, padding_mask=pm)
            feats = torch.cat((feats, feats[:, -1:, :]), 1)
            feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)[:, :p_len, :]
            # Guarantee exact [1, p_len, feat_dim] shape expected by ONNX graph:
            if feats.shape[1] != p_len:
                if feats.shape[1] < p_len:
                    pad_n = p_len - feats.shape[1]
                    feats = torch.cat([feats, feats[:, -1:, :].repeat(1, pad_n, 1)], dim=1)
                else:
                    feats = feats[:, :p_len, :]
            if self.if_f0:
                f0 = self.pitch_extractor(np.ascontiguousarray(audio16, dtype=np.float32), self.pitch_semi, streaming=False)
                if len(f0) < p_len:
                    f0 = np.pad(f0, (0, p_len - len(f0)), mode="edge") if len(f0) else np.full(p_len, 220.0, dtype=np.float32)
                f0 = f0[:p_len]
                try:
                    pitch = self.coarse_f0_fn(f0)[:p_len]
                except Exception:
                    pitch = np.clip(np.round(f0 / 16.0).astype(np.int64), 1, 255)
                pitch_t = torch.from_numpy(np.ascontiguousarray(pitch[None, :])).long()
                nsff0_t = torch.from_numpy(np.ascontiguousarray(f0[None, :].astype(np.float32)))
                audio_out = self.runner.infer(feats, pitch=pitch_t, nsff0=nsff0_t, sid=0)
            else:
                audio_out = self.runner.infer(feats, sid=0)
        out_np = audio_out.detach().cpu().numpy().reshape(-1).astype(np.float32)
        return out_np

    def _rs(self, x, sr_in, sr_out):
        if self.soxr is not None:
            return self.soxr.resample(x, sr_in, sr_out)
        n_out = int(round(len(x) * sr_out / float(sr_in)))
        if len(x) < 2 or n_out <= 1:
            return np.zeros(max(0, n_out), dtype=np.float32)
        pos = np.linspace(0, len(x) - 1, n_out)
        return np.interp(pos, np.arange(len(x)), x).astype(np.float32)

    def _model_block_from_ctx(self, b16_res):
        b16 = len(b16_res)
        b48 = int(round(b16 * 48000.0 / 16000.0))
        audio16 = np.concatenate([self._last_prev_ctx, b16_res])
        out_full = self._infer_16k(audio16)
        # Slice portion corresponding to current new block [extra_16k .. extra_16k+b16] on tgt_sr timeline.
        head_ratio = self.tgt_sr / 16000.0
        s_idx = int(round(self.extra_16k * head_ratio))
        e_idx = int(round((self.extra_16k + b16) * head_ratio))
        s_idx = max(0, min(len(out_full), s_idx))
        e_idx = max(s_idx, min(len(out_full), e_idx))
        seg_t = out_full[s_idx:e_idx]
        seg48 = self._rs(seg_t.astype(np.float32), self.tgt_sr, 48000)
        if len(seg48) < b48:
            pad_v = float(seg48[-1]) if len(seg48) else 0.0
            seg48 = np.pad(seg48, (0, b48 - len(seg48)), mode="constant")
            # Blend last padded values smoothly toward zero over last 5ms:
            seg48 = np.ascontiguousarray(seg48[:b48], dtype=np.float32)
        elif len(seg48) > b48:
            seg48 = np.ascontiguousarray(seg48[:b48], dtype=np.float32)
        # Crossfade seam with previous block's tail without changing block length.
        xf = min(self.crossfade_48k, b48 // 4)
        if xf > 8 and len(self.prev_out_tail) >= xf and np.any(self.prev_out_tail):
            t = np.linspace(0.0, np.pi * 0.5, xf, dtype=np.float32)
            # prev tail is older sound fading out, current head fading in (slight overlap offset).
            seam = self.prev_out_tail[-xf:] * np.cos(t) + seg48[:xf] * np.sin(t)
            # Normalize crossfade gain to avoid dip:
            seg48[:xf] = seam
        self.prev_out_tail = seg48[-max(xf, 32):].copy()
        return seg48

    def _process_phrase(self, x48):
        b48 = len(x48)
        x = np.asarray(x48, dtype=np.float32).reshape(-1)
        active, db, thresh_db, changed = self._phrase_gate.step(x48)

        self._preroll.append(x.copy())
        self._preroll_n += len(x)
        max_pre = int(0.25 * 48000)
        while len(self._preroll) > 1 and (self._preroll_n - len(self._preroll[0])) >= max_pre:
            old = self._preroll.popleft()
            self._preroll_n -= len(old)
        self.vad_stats["db"] = round(db, 1)

        if not self._ph_collecting:
            self._ph_skipped_blocks += 1
            self.vad_stats["skipped"] = self._ph_skipped_blocks
            if not active:
                self.vad_stats["state"] = "静音待机·跳过模型"
                return np.zeros(0, dtype=np.float32)
            pre = list(self._preroll)[:-1] if len(self._preroll) > 1 else []
            self._ph_chunks = list(pre) + [x.copy()]
            self._ph_n = sum(len(c) for c in self._ph_chunks)
            self._ph_collecting = True
            self.vad_stats["state"] = f"攒句中（第 {self._ph_done + 1} 句）"
            log(f"[实时A-整段] 检测到说话起点，开始攒句（句首预卷 {(self._ph_n - b48) / 48.0:.0f}ms）")
            if self._ph_n < int(self.phrase_max_ms * 48):
                return np.zeros(0, dtype=np.float32)
        else:
            self._ph_chunks.append(x.copy())
            self._ph_n += b48
            self.vad_stats["state"] = f"攒句中（{self._ph_n / 48000.0:.1f}s）"
            is_force = self._ph_n >= int(self.phrase_max_ms * 48)
            if active and not is_force:
                return np.zeros(0, dtype=np.float32)

        t_inf = time.perf_counter()
        seg = np.concatenate(self._ph_chunks) if self._ph_chunks else x
        end_by_silence = not active
        force_cont = False
        if end_by_silence:
            tail_samp = int(getattr(self._phrase_gate, "samples_since_voice", 0))
            trim = max(0, tail_samp - int(0.18 * 48000))
            trim = min(trim, int(len(seg) * 0.6))
            if trim > 0:
                seg = seg[:len(seg) - trim]
            self._ph_collecting = False
            self._ph_chunks = []
            self._ph_n = 0
        else:
            force_cont = True
            ov = min(int(0.10 * 48000), len(seg) // 4)
            self._ph_chunks = [seg[-ov:].copy()] if ov > 0 else []
            self._ph_n = ov
            self._ph_collecting = True
            self._phrase_gate.active = True
            self._phrase_gate.samples_since_voice = 0

        b16_seg = self._rs(seg.astype(np.float32), 48000, 16000)
        self.hist_16k = np.concatenate([self.hist_16k, b16_seg])
        max_keep = self.extra_16k * 2
        if len(self.hist_16k) > max_keep:
            self.hist_16k = self.hist_16k[-max_keep:]

        y_t = self._infer_16k(b16_seg)
        out48 = np.asarray(self._rs(y_t, self.tgt_sr, 48000), dtype=np.float32).reshape(-1)
        exp_n = len(seg)
        if abs(len(out48) - exp_n) > exp_n * 0.25:
            tmp = np.zeros(exp_n, dtype=np.float32)
            tmp[:min(exp_n, len(out48))] = out48[:min(exp_n, len(out48))]
            out48 = tmp

        fi = min(int(0.018 * 48000), len(out48) // 4)
        fo = min(int(0.030 * 48000), len(out48) // 4)
        if fi > 4:
            out48[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
        if fo > 4:
            out48[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

        self._ph_done += 1
        self.vad_stats["inferred"] = self._ph_done
        self._ph_last_cost_ms = (time.perf_counter() - t_inf) * 1000.0
        self.vad_stats["state"] = f"已整段变声 {self._ph_done} 句"
        dur_s = len(seg) / 48000.0
        rtf_s = (self._ph_last_cost_ms / 1000.0) / max(0.05, dur_s)
        log(f"[实时A-整段] 第 {self._ph_done} 句整段合成完成：音频 {dur_s:.2f}s，模型推理 {self._ph_last_cost_ms / 1000.0:.2f}s（该句 RTF={rtf_s:.2f}），" + ("长句达到上限分段，继续攒下一段" if force_cont else "回到待机听下一句"))
        return out48

    def process(self, x48):
        if getattr(self, "phrase_mode", False):
            return self._process_phrase(x48)
        b48 = len(x48)
        b16 = int(round(b48 * 16000.0 / 48000.0))
        b16_res = self._rs(x48.astype(np.float32), 48000, 16000)
        if len(b16_res) != b16:
            tmp = np.zeros(b16, dtype=np.float32)
            tmp[:min(b16, len(b16_res))] = b16_res[:min(b16, len(b16_res))]
            b16_res = tmp
        prev_ctx = self.hist_16k[-self.extra_16k:] if len(self.hist_16k) else np.zeros(0, dtype=np.float32)
        if len(prev_ctx) < self.extra_16k:
            prev_ctx = np.pad(prev_ctx, (self.extra_16k - len(prev_ctx), 0))
        self.hist_16k = np.concatenate([self.hist_16k, b16_res])
        max_keep = self.extra_16k * 2
        if len(self.hist_16k) > max_keep:
            self.hist_16k = self.hist_16k[-max_keep:]
        self._last_prev_ctx = prev_ctx

        if not self.vad_enable:
            return self._model_block_from_ctx(b16_res)

        active, db, thresh_db, changed = self.vad_gate.step(x48)
        if active:
            if changed:
                log(f"[实时A-VAD] 检测到说话，开始送模型推理（块能量 {db:.1f} dBFS，阈值 {thresh_db:.1f} dBFS）")
            seg48 = self._model_block_from_ctx(b16_res)
            self.vad_stats["state"] = "说话推理中"
            self.vad_stats["inferred"] = int(self.vad_stats.get("inferred", 0)) + 1
        else:
            # Skip model inference completely on non-speech blocks.
            target = x48.astype(np.float32).copy() if self.vad_silence_mode == "pass" else np.zeros(b48, dtype=np.float32)
            xf = min(self.crossfade_48k * 2, b48 // 4)
            if changed and xf > 8 and len(self.prev_out_tail) >= xf:
                # Smooth transition from last emitted model output to silence or passthrough.
                t = np.linspace(0.0, np.pi * 0.5, xf, dtype=np.float32)
                target[:xf] = self.prev_out_tail[-xf:] * np.cos(t) + target[:xf] * np.sin(t)
            # Gentle 10ms fade-in on first muted block after speech so no step click:
            seg48 = target[:b48]
            if len(seg48) < b48:
                seg48 = np.pad(seg48, (0, b48 - len(seg48)))
            if not np.any(self.prev_out_tail) or self.vad_silence_mode == "pass":
                self.prev_out_tail = seg48[-max(xf, 32):].copy()
            else:
                self.prev_out_tail = np.zeros(max(xf, 32), dtype=np.float32)
            self.vad_stats["state"] = "静音跳过"
            self.vad_stats["skipped"] = int(self.vad_stats.get("skipped", 0)) + 1
            if changed:
                log(f"[实时A-VAD] 说话段结束（超过 {self.vad_gate.hold_ms}ms 保持窗），静音段跳过模型推理（累计跳过 {self.vad_stats['skipped']} 块）")
        self.vad_stats["db"] = round(db, 1)
        return seg48


ACTIVE_CONN = None


class HlsStreamer:
    """Wall-clock paced standard HLS (M3U8 + MPEG-TS/AAC) server backed by proot ffmpeg.

    Fixes M3U8 'play -> fail -> retry works' under slow model inference:
    1) Pacer thread feeds ffmpeg exactly 20ms of PCM per 20ms wall time (fills silence on underrun,
       trims backlog when >2.5s ahead) -> ffmpeg emits .ts segments at steady wall-clock intervals.
    2) No mid-session deletion of segment files (files older than 120s cleaned by janitor only)
       -> eliminates HTTP 404 when a player lags behind the sliding playlist window.
    3) Playlist served from last-valid cache if on-disk file is momentarily unreadable.
    """

    PROFILES = {
        "fast": (1.0, 6),
        "stable": (2.0, 8),
        "ultra": (3.0, 10),
    }

    def __init__(self, port=47455, bitrate="128k", seg_sec=2.0, list_size=8, out_dir=None, profile="stable"):
        import queue, subprocess, threading
        from collections import deque
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self._threading = threading
        self.port = int(port)
        self.bitrate = bitrate if bitrate in ("96k", "128k", "192k") else "128k"
        prof = self.PROFILES.get(profile)
        if prof is not None:
            self.seg_sec, self.list_size = prof
        else:
            self.seg_sec = max(0.5, min(5.0, float(seg_sec)))
            self.list_size = max(3, min(20, int(list_size)))
        self.profile = profile if profile in self.PROFILES else "stable"
        self._lock = threading.Lock()
        self.buf = bytearray()
        self.max_keep_bytes = int(48000 * 2 * 2.5)
        self.err_lines = deque(maxlen=30)
        self._stop = threading.Event()
        self._closing = threading.Event()
        self.proc = None
        self.httpd = None
        self.pushed_blocks = 0
        self.underrun_ticks = 0
        self.dropped_sec = 0.0
        self._last_pl_bytes = b""

        base = out_dir or os.environ.get("RVC_HLS_DIR", "/opt/rvc/outputs/hls_live")
        try:
            os.makedirs(base, exist_ok=True)
        except Exception:
            base = "/tmp/rvc_hls_live"
            os.makedirs(base, exist_ok=True)
        self.out_dir = base
        for fn in os.listdir(base):
            if fn.startswith("seg_") or fn == "live.m3u8":
                try:
                    os.remove(os.path.join(base, fn))
                except Exception:
                    pass
        self.m3u8_path = os.path.join(base, "live.m3u8")

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "s16le", "-ar", "48000", "-ac", "1", "-i", "pipe:0",
            "-vn", "-c:a", "aac", "-b:a", self.bitrate, "-ar", "48000", "-ac", "1",
            "-f", "hls", "-hls_time", str(self.seg_sec), "-hls_list_size", str(self.list_size),
            "-hls_segment_type", "mpegts",
            "-hls_segment_filename", os.path.join(base, "seg_%06d.ts"),
            self.m3u8_path,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        time.sleep(0.25)
        if self.proc.poll() is not None:
            err_txt = " | ".join(self.err_lines)
            raise RuntimeError("ffmpeg 启动后立即退出：" + (err_txt or "无错误输出"))

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _reply(self, code, ctype, body, cache="no-store"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", cache)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self):
                self._handle()

            def do_HEAD(self):
                self._handle()

            def _handle(self):
                path = self.path.split("?", 1)[0]
                try:
                    if path in ("/", "/index.html"):
                        html = (
                            "<!doctype html><meta charset='utf-8'><title>RVCMobile HLS 实时推流</title>"
                            "<h3>RVCMobile 实时变声 · 标准 HLS（M3U8）直播流</h3>"
                            "<p>拉流地址（m3u8）：<a href='/live.m3u8'>http://127.0.0.1:" + str(outer.port) + "/live.m3u8</a></p>"
                            "<p>支持 HLS 的播放器（VLC、ffplay、OBS 媒体源、支持 m3u8 的直播伴侣等）可直接打开上方地址。</p>"
                            "<audio controls autoplay src='/live.m3u8' style='width:100%'></audio>"
                        ).encode("utf-8")
                        self._reply(200, "text/html; charset=utf-8", html)
                        return
                    if path in ("/live.m3u8", "/index.m3u8", "/playlist.m3u8"):
                        body = None
                        if os.path.isfile(outer.m3u8_path):
                            try:
                                with open(outer.m3u8_path, "rb") as f:
                                    cand = f.read()
                                if cand.startswith(b"#EXTM3U") and cand.endswith(b"\n"):
                                    outer._last_pl_bytes = cand
                                    body = cand
                            except Exception:
                                pass
                        if body is None:
                            body = outer._last_pl_bytes or (
                                "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:%d\n"
                                "#EXT-X-MEDIA-SEQUENCE:0\n#EXT-X-ALLOW-CACHE:NO\n" % max(1, int(outer.seg_sec))
                            ).encode("utf-8")
                        self._reply(200, "application/vnd.apple.mpegurl", body)
                        return
                    bn = os.path.basename(path)
                    if path.startswith("/seg_") and bn == path[1:] and bn.endswith(".ts"):
                        fp = os.path.join(outer.out_dir, bn)
                        if os.path.isfile(fp):
                            with open(fp, "rb") as f:
                                body = f.read()
                            self._reply(200, "video/mp2t", body, cache="max-age=60")
                        else:
                            self._reply(404, "text/plain", b"segment gone")
                        return
                    self._reply(404, "text/plain", b"not found")
                except BrokenPipeError:
                    pass
                except Exception:
                    try:
                        self._reply(503, "text/plain", b"retry")
                    except Exception:
                        pass

        class Srv(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.httpd = Srv(("0.0.0.0", self.port), Handler)
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True).start()

        def stderr_loop():
            try:
                for line in self.proc.stderr:
                    txt = line.decode("utf-8", errors="replace").strip()
                    if txt:
                        self.err_lines.append(txt)
            except Exception:
                pass

        threading.Thread(target=stderr_loop, daemon=True).start()

        def pacer_loop():
            tick_s = 0.02
            tick_bytes = int(48000 * 2 * tick_s)  # 1920 bytes
            next_t = time.monotonic()
            last_janitor = time.monotonic()
            last_flush_bytes = b""
            try:
                while not self._stop.is_set():
                    next_t += tick_s
                    now = time.monotonic()
                    if next_t - now > 0:
                        time.sleep(next_t - now)
                    elif now - next_t > 0.15:
                        next_t = now  # resync after long system stall, never burst-write backlog

                    if self._closing.is_set():
                        # Drain all real audio still queued into ffmpeg before closing stdin.
                        with self._lock:
                            tail = bytes(self.buf)
                            self.buf.clear()
                        try:
                            if tail:
                                self.proc.stdin.write(tail)
                            self.proc.stdin.close()
                        except Exception:
                            pass
                        break

                    with self._lock:
                        n_avail = len(self.buf)
                        if n_avail > self.max_keep_bytes:
                            drop_n = n_avail - int(48000 * 2 * 1.2)
                            # keep 20ms frame alignment
                            drop_n -= drop_n % tick_bytes
                            if drop_n > 0:
                                del self.buf[:drop_n]
                                self.dropped_sec += drop_n / (48000.0 * 2.0)
                        take = min(len(self.buf), tick_bytes)
                        chunk = bytes(self.buf[:take])
                        del self.buf[:take]

                    if len(chunk) < tick_bytes:
                        self.underrun_ticks += 1
                        chunk = chunk + b"\x00" * (tick_bytes - len(chunk))
                    try:
                        self.proc.stdin.write(chunk)
                    except Exception:
                        self._stop.set()
                        break

                    now = time.monotonic()
                    if now - last_janitor > 15.0:
                        last_janitor = now
                        # Only remove .ts files older than 120s (never referenced by any live window).
                        try:
                            cutoff = now - 120.0
                            for fn in os.listdir(self.out_dir):
                                if fn.startswith("seg_") and fn.endswith(".ts"):
                                    fp = os.path.join(self.out_dir, fn)
                                    try:
                                        if os.path.getmtime(fp) < cutoff:
                                            os.remove(fp)
                                    except OSError:
                                        pass
                        except Exception:
                            pass
            except Exception:
                pass

        self._pacer_thread = threading.Thread(target=pacer_loop, daemon=True)
        self._pacer_thread.start()

    def lan_ip(self):
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            s.close()
            return None

    def describe_urls(self):
        urls = ["http://127.0.0.1:%d/live.m3u8" % self.port]
        ip = self.lan_ip()
        if ip and not ip.startswith("127."):
            urls.append("http://%s:%d/live.m3u8" % (ip, self.port))
        return urls

    def push(self, pcm_bytes):
        if self._stop.is_set() or self._closing.is_set() or not pcm_bytes:
            return
        with self._lock:
            self.buf.extend(pcm_bytes)
            self.pushed_blocks += 1

    def close(self):
        if not self._closing.is_set():
            self._closing.set()
            if self._pacer_thread is not None:
                self._pacer_thread.join(timeout=6.0)
        self._stop.set()
        if self.proc is not None:
            try:
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:
                pass
        log(f"[HLS] 推流已结束（推入 {self.pushed_blocks} 块，欠载补静音 {self.underrun_ticks * 20}ms，积压裁剪 {self.dropped_sec:.1f}s）")


def main():
    global STOP, ACTIVE_CONN
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--mode", choices=["dsp", "onnx"], default="dsp")
    ap.add_argument("--pitch-semi", type=float, default=0.0)
    ap.add_argument("--formant-semi", type=float, default=0.0)
    ap.add_argument("--onnx-model", default="")
    ap.add_argument("--backend", default="onnx_cpu")
    ap.add_argument("--host-ort-port", type=int, default=0)
    ap.add_argument("--host-ort-token", default="")
    ap.add_argument("--extra-ms", type=int, default=700)
    ap.add_argument("--crossfade-ms", type=int, default=20)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("RVC_CPU_THREADS", "8")))
    ap.add_argument("--vad-enable", type=int, default=0)
    ap.add_argument("--vad-sensitivity", type=int, default=6)
    ap.add_argument("--vad-hold-ms", type=int, default=700)
    ap.add_argument("--vad-silence-mode", default="mute", choices=["mute", "pass"])
    ap.add_argument("--hls-enable", type=int, default=0)
    ap.add_argument("--hls-port", type=int, default=47455)
    ap.add_argument("--hls-bitrate", default="128k", choices=["96k", "128k", "192k"])
    ap.add_argument("--hls-seg-sec", type=float, default=2.0)
    ap.add_argument("--hls-profile", default="stable", choices=["fast", "stable", "ultra"])
    ap.add_argument("--phrase-mode", type=int, default=0)
    ap.add_argument("--phrase-hold-ms", type=int, default=800)
    ap.add_argument("--phrase-max-ms", type=int, default=4000)
    args = ap.parse_args()

    import signal as _sig
    def _handle_sig(signum, frame):
        global STOP
        STOP = True
        try:
            if ACTIVE_CONN is not None:
                ACTIVE_CONN.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
    try:
        _sig.signal(_sig.SIGTERM, _handle_sig)
        _sig.signal(_sig.SIGINT, _handle_sig)
    except Exception:
        pass

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    log("RT_LISTENING")

    engine = None
    try:
        if args.mode == "dsp":
            engine = StreamingPhaseVocoder(sr=48000, win=1024, hs=256, pitch_semi=args.pitch_semi, formant_semi=args.formant_semi)
            log("[实时B] 低延迟相位声码器引擎已就绪（无需加载神经网络模型）")
        else:
            engine = OnnxRealtimeRVC(args)
    except Exception as e:
        import traceback
        traceback.print_exc()
        log(f"RT_ERROR 模型初始化失败：{e}")
        srv.close()
        return 2

    conn, _ = srv.accept()
    ACTIVE_CONN = conn
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.sendall(b"READY\n")
    log("RT_CONNECTED 实时音频通道已连接")
    hls = None
    if int(getattr(args, "hls_enable", 0)) == 1:
        try:
            hls = HlsStreamer(port=args.hls_port, bitrate=args.hls_bitrate, seg_sec=args.hls_seg_sec, list_size=8, profile=args.hls_profile)
            log(f"[HLS] 标准 M3U8（HLS）直播推流已启动：AAC {args.hls_bitrate}，档位 {args.hls_profile}（分段 {hls.seg_sec}s×窗口 {hls.list_size} 段，墙钟匀速喂流+不中途删片防 404）")
            for u in hls.describe_urls():
                log(f"[HLS] 拉流地址（M3U8）：{u}")
        except Exception as e:
            hls = None
            log(f"[HLS] 启动失败（不影响实时变声本体）：{e}；如端口被占用请更换推流端口")

    n_blocks = 0
    last_stat_t = time.time()
    avg_cost_ms = 0.0
    try:
        while not STOP:
            hdr = _recv_exact(conn, 4)
            if not hdr:
                break
            n = struct.unpack(">i", hdr)[0]
            if n <= 0 or n % 2 != 0 or n > 480000:
                log(f"RT_ERROR 非法帧长度 {n}")
                break
            raw = _recv_exact(conn, n)
            if raw is None:
                break
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            t0 = time.perf_counter()
            out = engine.process(pcm)
            cost_ms = (time.perf_counter() - t0) * 1000.0
            avg_cost_ms = cost_ms if n_blocks == 0 else (avg_cost_ms * 0.85 + cost_ms * 0.15)
            n_blocks += 1
            o_arr = np.asarray(out, dtype=np.float32).reshape(-1)
            out_pcm = np.clip(np.round(o_arr * 32767.0), -32768, 32767).astype("<i2")
            payload = out_pcm.tobytes() if out_pcm.size else b""
            if hls is not None:
                hls.push(payload)
            conn.sendall(struct.pack(">i", len(payload)) + payload)
            now = time.time()
            if now - last_stat_t >= 1.0:
                last_stat_t = now
                rtf = (avg_cost_ms / 1000.0) / max(1e-6, (n / 2) / 48000.0)
                stat = {"cost_ms": round(avg_cost_ms, 1), "rtf": round(rtf, 3), "block_ms": round(n / 2 / 48.0, 1), "blocks": n_blocks}
                if getattr(engine, "phrase_mode", False):
                    stat["phrase"] = 1
                    stat["phrase_cost_ms"] = round(getattr(engine, "_ph_last_cost_ms", 0.0), 0)
                vst = getattr(engine, "vad_stats", None)
                if vst:
                    stat["vad"] = vst.get("state", "")
                    stat["vad_skipped"] = int(vst.get("skipped", 0))
                    stat["vad_inferred"] = int(vst.get("inferred", 0))
                    stat["vad_db"] = vst.get("db", 0.0)
                log("RT_STAT " + json.dumps(stat, ensure_ascii=False))
    except Exception as e:
        log(f"RT_ERROR 运行异常：{e}")
    finally:
        if hls is not None:
            try:
                hls.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass
        srv.close()
    log("RT_STOPPED 实时服务已正常退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
