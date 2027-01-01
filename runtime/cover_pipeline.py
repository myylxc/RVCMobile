#!/usr/bin/env python3
"""AI cover orchestrator calling official RVC inference CLI and official PyMSS separation.
Memory-heavy stages run sequentially in separate processes so Android phones stay within RAM budget.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import hashlib
import shutil
import threading
import time
import sys
import time
import uuid
from pathlib import Path

RVC_ROOT = Path("/opt/rvc/RVC")
PYTHON = sys.executable
ACTIVE_CHILDREN = []


def log(msg):
    print(f"[AI翻唱] {msg}", flush=True)


def handle_signal(signum, frame):
    for p in list(ACTIVE_CHILDREN):
        try:
            p.terminate()
        except Exception:
            pass
    sys.exit(128 + signum)


signal.signal(signal.SIGTERM, handle_signal)
signal.signal(signal.SIGINT, handle_signal)


def run_cmd(args, cwd=RVC_ROOT, log_file=None, extra_env=None):
    log("执行：" + " ".join(str(a) for a in args[:6]) + (" ..." if len(args) > 6 else ""))
    with open(log_file, "a", encoding="utf-8") if log_file else open(os.devnull, "w") as lf:
        p = subprocess.Popen(
            [str(a) for a in args],
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=({**os.environ, **extra_env} if extra_env else None),
        )
        ACTIVE_CHILDREN.append(p)
        stop_hb = threading.Event()
        t0 = time.time()
        clk = os.sysconf("SC_CLK_TCK") or 100
        def _tree_cpu_and_rss(root_pid):
            try:
                pids = {root_pid}
                # include descendant tracee processes (proot forks child python)
                for _ in range(3):
                    for d in os.listdir("/proc"):
                        if not d.isdigit():
                            continue
                        try:
                            st = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
                            if int(st[1]) in pids:
                                pids.add(int(d))
                        except Exception:
                            pass
                ticks = 0
                rss_kb = 0
                for pid in pids:
                    try:
                        st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
                        ticks += int(st[11]) + int(st[12])
                        for ln in open(f"/proc/{pid}/status"):
                            if ln.startswith("VmRSS:"):
                                rss_kb += int(ln.split()[1])
                                break
                    except Exception:
                        pass
                return ticks / float(clk), rss_kb // 1024
            except Exception:
                return 0.0, 0
        last_stat = {"t": 0.0, "cpu": -1.0}
        def _heartbeat():
            while not stop_hb.wait(15):
                if p.poll() is None:
                    secs = int(time.time() - t0)
                    cpu_s, rss_mb = _tree_cpu_and_rss(p.pid)
                    prev_cpu = last_stat["cpu"]
                    last_stat.update(t=time.time(), cpu=cpu_s)
                    if prev_cpu < 0:
                        hint = "CPU 正在计算" if cpu_s > 1 else "等待/初始化中"
                    else:
                        # 15s window delta
                        dc = cpu_s - prev_cpu
                        sb_mode = (extra_env or {}).get("RVC_SYNTH_BACKEND", os.environ.get("RVC_SYNTH_BACKEND", ""))
                        if dc > 0.5:
                            hint = f"近15秒CPU占用≈{int(min(100, dc / 15.0 * 100))}%"
                        elif sb_mode in ("onnx_qnn", "onnx_nnapi"):
                            hint = "等待宿主桥声码器返回（推理在宿主 Java 进程执行，子进程CPU不增长属正常）"
                        else:
                            hint = "⚠️ 近15秒子进程CPU几乎未增长（若声码器在宿主桥运行则属正常等待）"
                    msg = f"[AI翻唱] 运行中…总用时 {secs}s | 子进程CPU累计 {int(cpu_s)}s | 内存RSS {rss_mb}MB | {hint}"
                    print(msg, flush=True)
                    try:
                        lf.write(msg + "\n"); lf.flush()
                    except Exception:
                        pass
        hb = threading.Thread(target=_heartbeat, daemon=True)
        hb.start()
        try:
            for line in p.stdout:
                text = line.rstrip()
                if text:
                    print(text, flush=True)
                    if log_file:
                        lf.write(text + "\n")
                        lf.flush()
            code = p.wait()
        finally:
            stop_hb.set()
            if p in ACTIVE_CHILDREN:
                ACTIVE_CHILDREN.remove(p)
        return code


def convert_vocal(vocal_path, args, job_dir, stage_log):
    model_path = Path(args.model)
    if not model_path.is_absolute() and model_path.suffix == ".pth":
        model_path = RVC_ROOT / "assets/weights" / model_path.name
    model_path = model_path.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"RVC 音色模型不存在：{model_path}")
    out_vocal = job_dir / "converted_vocal.wav"
    cmd = [
        PYTHON, "-m", "infer.cli",
        "--model", str(model_path),
        "--input", str(vocal_path),
        "--output", str(out_vocal),
        "--pitch", str(args.pitch),
        "--index-rate", str(args.index_rate),
        "--resample-sr", str(args.resample_sr),
        "--rms-mix-rate", str(args.rms_mix_rate),
        "--protect", str(args.protect),
        "--format", "wav",
        "--overwrite",
        "--low-vram",
    ]
    cmd[1:3] = ["-u", "/opt/rvc/scripts/rvc_cli_threaded.py"]
    if args.speaker_id is not None:
        cmd += ["--speaker-id", str(args.speaker_id)]
    if args.index:
        cmd += ["--index", str(args.index)]
    h_in = hashlib.sha256()
    with open(vocal_path, "rb") as vf:
        for blk in iter(lambda: vf.read(1024 * 1024), b""):
            h_in.update(blk)
    sb = getattr(args, "synth_backend", "pytorch")
    onnx_tag = ""
    om = getattr(args, "onnx_model", "") or ""
    if om:
        try:
            _op = Path(om)
            if _op.is_file():
                onnx_tag = f"{om}:{_op.stat().st_size}:{_op.stat().st_mtime_ns}"
        except Exception:
            onnx_tag = om
    ns_raw = f"{h_in.hexdigest()[:16]}|{model_path.name}|{model_path.stat().st_size}|{args.pitch}|{args.protect}|{args.rms_mix_rate}|{args.resample_sr}|{args.speaker_id}|{args.segment_sec}|{args.threads}|{sb}|{onnx_tag}"
    cache_dir = job_dir.parent / ".seg_cache" / hashlib.blake2b(ns_raw.encode(), digest_size=10).hexdigest()
    try:
        (job_dir / "cache_dir_name.txt").write_text(cache_dir.name, encoding="utf-8")
    except Exception:
        pass
    preview_dir = job_dir / "segments"
    preview_dir.mkdir(parents=True, exist_ok=True)
    extra_env = {
        "RVC_LOW_VRAM_SEG_SEC": str(args.segment_sec),
        "RVC_SEG_CACHE_DIR": str(cache_dir),
        "RVC_SEG_PREVIEW_DIR": str(preview_dir),
        "RVC_SYNTH_BACKEND": str(sb),
        "RVC_ONNX_MODEL": str(om),
        "RVC_HOST_ORT_PORT": str(getattr(args, "host_ort_port", 0) or 0),
        "RVC_HOST_ORT_TOKEN": str(getattr(args, "host_ort_token", "") or ""),
    }
    if sb != "pytorch":
        log(f"声码器合成后端：{sb}（ONNX 模型 {Path(args.onnx_model).name if args.onnx_model else '未指定'}；注意首次切换后端需重算未命中段）")
    log(f"开始调用官方 RVC 推理（原版低内存分段模式，每段约 {args.segment_sec} 秒，{args.threads} 线程；支持逐段试听与断点续算）")
    code = run_cmd(cmd, log_file=stage_log, extra_env=extra_env)
    if code != 0 and args.index_rate != 0 and args.index is None:
        log("未找到可用索引或首次转换失败，按官方纯推理模式（index_rate=0）重试一次")
        cmd[cmd.index("--index-rate") + 1] = "0"
        code = run_cmd(cmd, log_file=stage_log, extra_env=extra_env)
    if code != 0 or not out_vocal.is_file():
        raise RuntimeError(f"RVC 推理未完成，退出码 {code}；详细日志见 {stage_log}。已算完的段已缓存且可试听，可在「历史记录」点击该任务的「继续推理」从断点接上")
    shutil.rmtree(cache_dir, ignore_errors=True)
    try:
        (job_dir.parent / ".seg_cache").rmdir()
    except Exception:
        pass
    return out_vocal


def save_wav_copy(src_path, dst_path):
    import soundfile as sf
    import numpy as np
    a, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    tmp = str(dst_path) + ".tmp.wav"
    sf.write(tmp, a, sr, subtype="PCM_16")
    os.replace(tmp, str(dst_path))


def build_segment_aligned_accompaniment(a, vsr, vocal_len, job_dir):
    """Slice accompaniment piecewise so each piece matches its converted vocal segment's exact length and timeline start."""
    import numpy as np
    meta_p = job_dir / "segments" / "seg_meta.json"
    if not meta_p.is_file():
        out = np.zeros(vocal_len, dtype=np.float32)
        n = min(len(a), vocal_len)
        out[:n] = a[:n]
        return out
    try:
        segs = json.loads(meta_p.read_text(encoding="utf-8")).get("segments", [])
    except Exception:
        segs = []
    if not segs:
        out = np.zeros(vocal_len, dtype=np.float32)
        n = min(len(a), vocal_len)
        out[:n] = a[:n]
        return out
    pieces = []
    pos_frames = 0
    padded_tail_sec = 0.0
    for e in sorted(segs, key=lambda x: int(x.get("seg", 0))):
        frames = int(e.get("frames", 0))
        if frames <= 0:
            continue
        start = int(round(float(e.get("start_sec", 0.0)) * vsr))
        end = start + frames
        piece = np.zeros(frames, dtype=np.float32)
        if start < len(a):
            s_end = min(len(a), end)
            take = max(0, s_end - start)
            piece[:take] = a[start:start + take]
            if take < frames:
                padded_tail_sec += (frames - take) / float(vsr)
        else:
            padded_tail_sec += frames / float(vsr)
        pieces.append(piece)
        pos_frames += frames
    out = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    if len(out) < vocal_len:
        out = np.pad(out, (0, vocal_len - len(out)))
    elif len(out) > vocal_len:
        out = out[:vocal_len]
    log(f"伴奏已按 {len(pieces)} 个分段逐段对齐切片合并（与分段人声逐段等长，合计 {len(out)/float(vsr):.1f}s）")
    if padded_tail_sec > 0.05:
        log(f"注意：伴奏长度不足，末尾约 {padded_tail_sec:.1f}s 以静音补齐")
    return out


def mix_tracks(vocal_path, accomp_path, args, job_dir):
    import numpy as np
    import soundfile as sf
    import soxr

    log("混合翻唱人声与伴奏（按分段长度逐段对齐）")
    v, vsr = sf.read(str(vocal_path), dtype="float32", always_2d=True)
    v = v.mean(axis=1)
    a, asr = sf.read(str(accomp_path), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if asr != vsr:
        a = soxr.resample(a, asr, vsr, quality="HQ")
    a_aligned = build_segment_aligned_accompaniment(a, vsr, len(v), job_dir)
    n = len(v)
    v = v[:n]
    a_aligned = a_aligned[:n]
    mix = v * float(args.vocal_gain) + a_aligned * float(args.accompaniment_gain)
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.98:
        mix *= 0.98 / peak
        log(f"峰值 {peak:.3f} 超限，已整体缩放至 0.98 防止削波")
    wav_out = job_dir / "ai_cover.wav"
    sf.write(str(wav_out), mix, vsr, subtype="FLOAT")
    used_accomp = job_dir / "used_accompaniment.wav"
    sf.write(str(used_accomp), a_aligned * float(args.accompaniment_gain), vsr, subtype="PCM_16")

    fmt = args.format.lower()
    final_out = job_dir / f"ai_cover.{fmt}"
    if fmt == "wav":
        if wav_out.resolve() != final_out.resolve():
            shutil.copyfile(wav_out, final_out)
    elif fmt == "flac":
        sf.write(str(final_out), mix, vsr, format="FLAC")
    else:
        codec = "libmp3lame" if fmt == "mp3" else "aac"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_out), "-c:a", codec, "-b:a", "256k", str(final_out)],
            check=True,
        )
    orig_accomp_copy = job_dir / "original_accompaniment.wav"
    return final_out, job_dir / "converted_vocal.wav", (orig_accomp_copy if orig_accomp_copy.is_file() else used_accomp)


def main():
    p = argparse.ArgumentParser(description="Official RVC + PyMSS one-click AI cover")
    p.add_argument("--input", required=True)
    p.add_argument("--model", required=True, help=".pth filename in assets/weights or full path")
    p.add_argument("--pitch", type=int, default=0)
    p.add_argument("--index", default="")
    p.add_argument("--index-rate", type=float, default=0.3)
    p.add_argument("--rms-mix-rate", type=float, default=1.0)
    p.add_argument("--protect", type=float, default=0.33)
    p.add_argument("--resample-sr", type=int, default=0)
    p.add_argument("--speaker-id", type=int)
    p.add_argument("--vocal-gain", type=float, default=1.0)
    p.add_argument("--accompaniment-gain", type=float, default=0.85)
    p.add_argument("--format", choices=["wav", "flac", "mp3", "m4a"], default="wav")
    p.add_argument("--skip-separation", action="store_true", help="Input is already clean vocals")
    p.add_argument("--accompaniment", default="", help="Optional explicit accompaniment audio path (guest path)")
    p.add_argument("--result-json", default="")
    p.add_argument("--job-dir", default="", help="Optional explicit job output directory")
    p.add_argument("--threads", type=int, default=int(os.environ.get("RVC_CPU_THREADS", "6")))
    p.add_argument("--segment-sec", type=int, default=int(os.environ.get("RVC_LOW_VRAM_SEG_SEC", "15")))
    p.add_argument("--synth-backend", default="pytorch", choices=["pytorch", "onnx_cpu", "onnx_qnn", "onnx_nnapi"])
    p.add_argument("--onnx-model", default="")
    p.add_argument("--host-ort-port", type=int, default=0)
    p.add_argument("--host-ort-token", default="")
    args = p.parse_args()
    th = max(1, min(64, args.threads))
    args.threads = th
    for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RVC_CPU_THREADS"):
        os.environ[k] = str(th)
    log(f"CPU 推理线程数设置为 {th}")

    t0 = time.time()
    src = Path(args.input).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"输入音频不存在：{src}")
    job_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    job_dir = Path(args.job_dir).resolve() if args.job_dir else Path("/mnt/rvc/outputs") / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    stage_log = job_dir / "pipeline.log"
    log(f"任务目录：{job_dir}")

    custom_accomp = Path(args.accompaniment).resolve() if args.accompaniment else None
    if custom_accomp is not None and not custom_accomp.is_file():
        raise FileNotFoundError(f"所选伴奏文件不存在：{custom_accomp}")
    orig_accomp_dst = job_dir / "original_accompaniment.wav"

    if args.skip_separation:
        vocal = str(src)
        log("已勾选「输入已是纯人声」：跳过 PyMSS 人声分离，直接对纯人声进行官方 RVC 转换")
        if custom_accomp is not None:
            accomp = str(custom_accomp)
            if not orig_accomp_dst.is_file():
                save_wav_copy(accomp, orig_accomp_dst)
            log("已选择伴奏：转换全部完成后，会把合成后的人声与所选伴奏按分段长度逐段对齐混合成完整成品，同时保留可单独下载的纯人声")
        else:
            accomp = None
            log("纯人声模式未选择伴奏：将输出纯翻唱人声成品（如想混伴奏可勾选伴奏后重跑，已算分段会走缓存秒过）")
    else:
        sep_json = job_dir / "separation_result.json"
        vocal, sep_accomp = None, None
        if sep_json.is_file():
            try:
                info_old = json.loads(sep_json.read_text(encoding="utf-8"))
                if Path(info_old["vocal"]).is_file():
                    vocal, sep_accomp = info_old["vocal"], info_old["accompaniment"]
                    log("续推检测到本任务已完成人声分离，直接复用分离结果（跳过重跑 PyMSS 分离）")
            except Exception:
                vocal = None
        if vocal is None:
            sep_cmd = [
                PYTHON, "/opt/rvc/scripts/cover_separate_step.py",
                "--input", str(src),
                "--work-dir", str(job_dir / "separated"),
                "--model-id", "vocals-bs-roformer-368",
                "--threads", str(args.threads),
                "--result-json", str(sep_json),
            ]
            code = run_cmd(sep_cmd, log_file=stage_log)
            if code != 0 or not sep_json.is_file():
                raise RuntimeError(f"人声伴奏分离失败（退出码 {code}），日志：{stage_log}。可在历史记录点击继续推理重试")
            info = json.loads(sep_json.read_text(encoding="utf-8"))
            vocal, sep_accomp = info["vocal"], info["accompaniment"]
        if custom_accomp is not None:
            accomp = str(custom_accomp)
            log("使用你手动选择的伴奏进行最终混音（分离模型提取的人声用于 RVC 转换）")
        else:
            accomp = sep_accomp
        if not orig_accomp_dst.is_file():
            save_wav_copy(accomp, orig_accomp_dst)

    converted = convert_vocal(vocal, args, job_dir, stage_log)
    if args.skip_separation and custom_accomp is None:
        # Pure-vocal input without an accompaniment selected: output the converted vocal directly.
        final_out = job_dir / f"ai_cover.{args.format}"
        if args.format == "wav":
            shutil.copyfile(converted, final_out)
        elif args.format == "flac":
            import soundfile as _sf
            _d, _sr = _sf.read(str(converted), dtype="float32")
            _sf.write(str(final_out), _d, _sr, format="FLAC")
        else:
            codec = "libmp3lame" if args.format == "mp3" else "aac"
            subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(converted), "-c:a", codec, "-b:a", "256k", str(final_out)], check=True)
        accomp_copy = None
    else:
        final_out, _, accomp_copy = mix_tracks(converted, accomp, args, job_dir)

    result = {
        "ok": True,
        "job_id": job_id,
        "output": str(final_out),
        "converted_vocal": str(converted),
        "accompaniment": str(accomp_copy) if accomp_copy else None,
        "elapsed_seconds": round(time.time() - t0, 1),
        "guest_log": str(stage_log),
    }
    (job_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.result_json:
        Path(args.result_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"全部完成，用时 {result['elapsed_seconds']} 秒，成品：{final_out}")
    print("RVC_RESULT_JSON=" + json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"RVC_ERROR={e}", flush=True)
        raise SystemExit(1)
