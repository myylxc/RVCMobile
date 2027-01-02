#!/usr/bin/env python3
"""Official full-feature RVC training orchestrator for RVCMobile (proot guest).

Runs inside proot with cwd /opt/rvc/RVC. Invokes official RVC modules unchanged:
  1. python -m train.preprocess                  (切片与重采样)
  2. python -m train.dataset.extract_f0          (AstraF0 音高)
  3. python -m train.dataset.extract_hubert_feature  (官方 HuBERT 特征)
  4. python -m train.train                       (官方完整训练 / 断点续训)
  5. python -m train.train_index                 (FAISS 特征索引)

Resumable by default: official train.py auto-picks latest matching G/D checkpoint pair
in logs/<exp>. Stopping keeps the last saved checkpoint.
"""
import argparse
import copy
import glob
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

CUR_PROC = None


def log(msg):
    print(f"[训练] {msg}", flush=True)


def _handle_sig(signum, frame):
    global CUR_PROC
    if CUR_PROC is not None and CUR_PROC.poll() is None:
        try:
            os.killpg(os.getpgid(CUR_PROC.pid), signal.SIGTERM)
        except Exception:
            pass
    log(f"收到停止信号({signum})，已通知当前官方训练子进程安全退出；已保存的检查点均已保留，可在下次以同名实验继续训练。")
    sys.exit(130)


signal.signal(signal.SIGTERM, _handle_sig)
signal.signal(signal.SIGINT, _handle_sig)


def run_stage(stage_key, stage_label, cmd, exp_dir, threads, stage_no, stage_total):
    global CUR_PROC
    log(f"[TRAIN-STAGE] {stage_no}/{max(1, stage_total)} {stage_key} {stage_label}")
    log(f"执行官方模块：{' '.join(cmd)}")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = str(max(1, threads))
    env["MKL_NUM_THREADS"] = str(max(1, threads))
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = str(max(1, min(threads, 4)))
    env["NUMBA_NUM_THREADS"] = str(max(1, min(threads, 4)))
    env["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
    env["MALLOC_ARENA_MAX"] = "2"
    env["PYTHONUNBUFFERED"] = "1"
    env["TMPDIR"] = "/tmp"
    os.makedirs("/tmp/numba_cache", exist_ok=True)
    os.makedirs("/dev/shm", exist_ok=True)

    Path(exp_dir).mkdir(parents=True, exist_ok=True)
    stage_log = Path(exp_dir) / f"{stage_key}_cli.log"
    log_fp = open(stage_log, "ab", buffering=0)

    re_epoch = re.compile(r"训练轮次[：:]\s*(\d+)\s*\[(\d+)%\]")
    re_done = re.compile(r"====>\s*轮次[：:]\s*(\d+)\s*(.*)")
    re_loss = re.compile(r"loss_disc=([0-9.]+),\s*loss_gen=([0-9.]+),\s*loss_fm=([0-9.]+),\s*loss_mel=([0-9.]+),\s*loss_kl=([0-9.]+)")
    cur_epoch = {"v": None, "pct": "0", "step": ""}

    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=os.environ.get("RVC_TRAIN_CWD", "/opt/rvc/RVC"), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=0, start_new_session=True)
    CUR_PROC = proc
    try:
        buf = b""
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("utf-8", errors="replace").rstrip("\r")
                print(line, flush=True)
                try:
                    log_fp.write((line + "\n").encode("utf-8", errors="replace"))
                except Exception:
                    pass
                m = re_epoch.search(line)
                if m:
                    cur_epoch["v"] = int(m.group(1))
                    cur_epoch["pct"] = m.group(2)
                    print(f"[TRAIN-PROGRESS] epoch={m.group(1)} pct={m.group(2)} step={cur_epoch['step']} elapsed={time.time()-t0:.0f}s", flush=True)
                m2 = re_loss.search(line)
                if m2:
                    mstep = re.search(r"\[(\d+),\s*[0-9.]+\]", line)
                    if mstep:
                        cur_epoch["step"] = mstep.group(1)
                    print(f"[TRAIN-LOSS] epoch={cur_epoch['v']} step={cur_epoch['step']} loss_disc={m2.group(1)} loss_gen={m2.group(2)} loss_mel={m2.group(4)} loss_kl={m2.group(5)} elapsed={time.time()-t0:.0f}s", flush=True)
                md = re_done.search(line)
                if md:
                    print(f"[TRAIN-EPOCH-DONE] epoch={md.group(1)} elapsed={time.time()-t0:.0f}s", flush=True)
        if buf.strip():
            line = buf.decode("utf-8", errors="replace")
            print(line, flush=True)
        code = proc.wait()
    finally:
        CUR_PROC = None
        try:
            proc.stdout.close()
        except Exception:
            pass
        log_fp.close()
    dt = time.time() - t0
    if code != 0:
        raise SystemExit(f"[训练] 阶段「{stage_label}」退出码 {code}（耗时 {dt:.1f}s）。已保存数据与断点均保留，可排查后重新执行本阶段。")
    log(f"阶段「{stage_label}」完成，耗时 {dt:.1f}s")


def normalize_inputs(input_dir, exp_dir, sr_num):
    """Convert every training audio file to 16-bit mono PCM WAV so official preprocess reads 100% clean wav."""
    src = Path(input_dir)
    if not src.is_dir():
        raise SystemExit(f"[训练] 训练素材目录不存在：{input_dir}")
    files = []
    for ext in ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a", "*.aac", "*.opus"):
        files.extend(glob.glob(str(src / ext)))
    files = sorted(set(files))
    if not files:
        raise SystemExit(f"[训练] 目录中未找到可用音频（支持 wav/mp3/flac/ogg/m4a）：{input_dir}")
    norm_dir = Path(exp_dir) / "raw_wav_16k_pcm"
    # Put normalized wavs outside exp_dir to avoid official preprocess scanning nested folders or stale files.
    norm_dir = Path("logs") / (Path(exp_dir).name + "_norm_src")
    if norm_dir.exists():
        shutil.rmtree(norm_dir)
    norm_dir.mkdir(parents=True, exist_ok=True)
    log(f"正在用 ffmpeg 统一转码 {len(files)} 个训练音频到 {sr_num}Hz 单声道 WAV …")
    for i, f in enumerate(files):
        out_wav = norm_dir / f"clip_{i:05d}.wav"
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", os.path.abspath(f), "-vn",
               "-ac", "1", "-ar", str(sr_num), "-c:a", "pcm_s16le", str(out_wav)]
        r = subprocess.run(cmd, cwd=os.environ.get("RVC_TRAIN_CWD", "/opt/rvc/RVC"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        if r.returncode != 0 or not out_wav.is_file():
            log(f"警告：跳过无法解码的文件 {os.path.basename(f)}（{r.stderr.decode('utf-8', errors='replace')[:160]}）")
        elif out_wav.stat().st_size <= 44:
            out_wav.unlink(missing_ok=True)
            log(f"警告：跳过空音频文件 {os.path.basename(f)}")
    wavs = sorted(norm_dir.glob("*.wav"))
    if not wavs:
        raise SystemExit("[训练] ffmpeg 转码后没有可用 WAV 音频，请检查素材文件是否完整可播放。")
    log(f"转码完成：{len(wavs)} 个有效 WAV，开始官方切片。")
    return str(norm_dir)


def write_config_and_filelist(args, exp_dir, sr2, sr_num, fea_dim):
    cfg_path = Path(exp_dir) / "config.json"
    if not cfg_path.exists():
        cfg_rel = f"v1/{sr2}.json" if (args.version == "v1" or sr2 == "40k") else f"v2/{sr2}.json"
        with open(f"configs/{cfg_rel}", "r", encoding="utf-8") as f:
            cfg = copy.deepcopy(json.load(f))
        cfg.pop("speaker_info", None)
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=4, sort_keys=True)
            f.write("\n")
        log(f"已按官方配置写入 {cfg_path}（{cfg_rel}）")

    lines = []
    gt_dir = os.path.join(exp_dir, "0_gt_wavs")
    feature_dir = os.path.join(exp_dir, f"3_feature{fea_dim}")
    f0_dir = os.path.join(exp_dir, "2a_f0")
    f0nsf_dir = os.path.join(exp_dir, "2b-f0nsf")
    missing_feat = 0
    for wav_path in sorted(glob.glob(os.path.join(gt_dir, "*.wav"))):
        name = os.path.splitext(os.path.basename(wav_path))[0]
        fea_p = os.path.join(feature_dir, name + ".npy")
        if not os.path.isfile(fea_p):
            missing_feat += 1
            continue
        if args.if_f0 == 1:
            p0 = os.path.join(f0_dir, name + ".wav.npy")
            p1 = os.path.join(f0nsf_dir, name + ".wav.npy")
            if not (os.path.isfile(p0) and os.path.isfile(p1)):
                missing_feat += 1
                continue
            lines.append(f"{wav_path}|{fea_p}|{p0}|{p1}|{args.spk_id}")
        else:
            lines.append(f"{wav_path}|{fea_p}|{args.spk_id}")
    if not lines:
        raise SystemExit(f"[训练] 没有配齐特征的切片（缺失特征文件 {missing_feat} 个）。请先完整执行「官方切片预处理」和「F0/HuBERT 特征提取」。")

    # Official RVC mute samples keep silence classification stable.
    for _ in range(2):
        if args.if_f0 == 1:
            lines.append(f"logs/mute/0_gt_wavs/mute{sr2}.wav|logs/mute/3_feature{fea_dim}/mute.npy|logs/mute/2a_f0/mute.wav.npy|logs/mute/2b-f0nsf/mute.wav.npy|{args.spk_id}")
        else:
            lines.append(f"logs/mute/0_gt_wavs/mute{sr2}.wav|logs/mute/3_feature{fea_dim}/mute.npy|{args.spk_id}")
    random.Random(1234).shuffle(lines)
    fl_path = Path(exp_dir) / "filelist.txt"
    fl_tmp = Path(str(fl_path) + ".tmp")
    fl_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(str(fl_tmp), str(fl_path))
    log(f"已生成官方训练 filelist.txt：共 {len(lines)} 行（含官方静音样本），缺失特征切片 {missing_feat} 个已自动略过")


def materialize_indices(exp_dir, exp_name):
    """Ensure real .index files (not proot-only absolute symlinks) exist in assets/indices."""
    out_dir = Path("assets/indices")
    out_dir.mkdir(parents=True, exist_ok=True)
    linked = []
    for pat in ("added_IVF*.index", "trained_IVF*.index"):
        for src in sorted(Path(exp_dir).glob(pat)):
            real = src.resolve()
            if not real.is_file():
                continue
            dest = out_dir / f"{exp_name}_{src.name}" if src.name.startswith("added_") else out_dir / f"{exp_name}_{src.name}"
            # Also write canonical name without exp prefix if not colliding.
            plain = out_dir / src.name
            for target in (plain, dest):
                try:
                    if target.exists() or target.is_symlink():
                        if os.path.samefile(real, target):
                            continue
                        target.unlink()
                    try:
                        os.link(real, target)
                    except OSError:
                        shutil.copy2(real, target)
                    linked.append(str(target))
                except Exception as e:
                    log(f"警告：索引写入 {target} 失败：{e}")
    if linked:
        log("索引文件已落盘到 assets/indices（真实文件，可直接被翻唱选用）：" + "、".join(sorted(set(linked))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--input-dir", default="")
    ap.add_argument("--sr", choices=("32k", "40k", "48k"), default="40k")
    ap.add_argument("--version", choices=("v1", "v2"), default="v2")
    ap.add_argument("--spk-id", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--total-epoch", type=int, default=100)
    ap.add_argument("--save-epoch", type=int, default=10)
    ap.add_argument("--if-latest", type=int, choices=(0, 1), default=1)
    ap.add_argument("--save-every-weights", type=int, choices=(0, 1), default=1)
    ap.add_argument("--if-f0", type=int, choices=(0, 1), default=1)
    ap.add_argument("--pretrain-g", default="")
    ap.add_argument("--pretrain-d", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=3.7)
    ap.add_argument("--index-workers", type=int, default=4)
    ap.add_argument("--force-features", type=int, choices=(0, 1), default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dataloader-workers", type=int, default=0)
    ap.add_argument("--stage-preprocess", type=int, choices=(0, 1), default=1)
    ap.add_argument("--stage-f0", type=int, choices=(0, 1), default=1)
    ap.add_argument("--stage-hubert", type=int, choices=(0, 1), default=1)
    ap.add_argument("--stage-train", type=int, choices=(0, 1), default=1)
    ap.add_argument("--stage-index", type=int, choices=(0, 1), default=1)
    args = ap.parse_args()

    if args.seconds <= 0.3:
        raise SystemExit("[训练] 切片秒数必须大于 0.3（与官方一致）")
    if not re.fullmatch(r"[A-Za-z0-9_.\u4e00-\u9fff-]{1,48}", args.exp_name):
        raise SystemExit("[训练] 实验名只允许中英文、数字、下划线、短横线（1~48 字符），不能包含斜杠或竖线")

    os.chdir(os.environ.get("RVC_TRAIN_CWD", "/opt/rvc/RVC"))
    exp_dir = os.path.join("logs", args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    sr2 = args.sr
    sr_num = {"32k": 32000, "40k": 40000, "48k": 48000}[sr2]
    fea_dim = 256 if args.version == "v1" else 768
    py = sys.executable

    if args.stage_train and not args.stage_preprocess:
        # Official resume compatibility: even skip-data resume ensures config/filelist exist below.
        pass

    plan = []
    if args.stage_preprocess:
        plan.append(("preprocess", "官方数据切片预处理"))
    if args.stage_f0 and args.if_f0 == 1:
        plan.append(("f0", "官方 AstraF0 音高提取"))
    if args.stage_hubert:
        plan.append(("hubert", "官方 HuBERT 特征提取"))
    if args.stage_train:
        plan.append(("train", "官方模型训练/断点续训"))
    if args.stage_index:
        plan.append(("index", "官方 FAISS 特征索引训练"))

    log(f"实验名={args.exp_name} | 版本={args.version} | 采样率={sr2} | 音高F0={'开(NSF)' if args.if_f0==1 else '关'} | batch_size={args.batch_size} | 总轮数={args.total_epoch} | 每{args.save_epoch}轮保存")
    log(f"本次计划执行 {len(plan)} 个阶段：{' → '.join(lbl for _, lbl in plan) if plan else '无（请勾选至少一个阶段）'}")
    log(f"训练线程={args.threads}，设备=纯 CPU（无显卡，官方自动使用 CPU 训练模式，不使用混合精度 FP16）")
    log(f"数据加载器 DataLoader 工作进程 num_workers={args.dataloader_workers}（默认 0 为主进程直接读取，规避 Android proot /dev/shm SemLock 权限错误）")
    if args.stage_train:
        log("断点续训说明：官方 train.py 会自动寻找本实验目录下最新的 G_*/D_* 配对检查点（含 G_2333333 最新检查点），无需手动指定即可接着上次进度继续训练。")

    t_all = time.time()
    total = len(plan)
    done = 0
    for key, label in plan:
        done += 1
        if key == "preprocess":
            if not args.input_dir:
                raise SystemExit("[训练] 执行切片预处理需要选择训练素材（--input-dir）")
            norm_dir = normalize_inputs(args.input_dir, exp_dir, sr_num)
            cmd = [py, "-u", "-m", "train.preprocess", "--input", norm_dir, "--sr", str(sr_num),
                   "--workers", str(max(1, args.workers)), "--exp-dir", exp_dir,
                   "--seconds", str(args.seconds)]
            run_stage("preprocess", label, cmd, exp_dir, args.threads, done, total)
            n_out = len(list((Path(exp_dir) / "0_gt_wavs").glob("*.wav")))
            log(f"官方预处理产物检查：0_gt_wavs 中共有 {n_out} 个训练切片 WAV")
            if n_out == 0:
                raise SystemExit("[训练] 官方预处理没有产出任何切片（音频可能过短、全静音或低于切分长度）。请换用更长/更清晰的干声素材，或将切分秒数适当调小（需 >0.3）。")
        elif key == "f0":
            cmd = [py, "-u", "-m", "train.dataset.extract_f0", "--exp-dir", exp_dir]
            if args.force_features == 1:
                cmd.append("--force")
            run_stage("f0", label, cmd, exp_dir, args.threads, done, total)
        elif key == "hubert":
            cmd = [py, "-u", "-m", "train.dataset.extract_hubert_feature", "--exp-dir", exp_dir,
                   "--device", "cpu", "--version", args.version, "--half", "false"]
            if args.force_features == 1:
                cmd.append("--force")
            run_stage("hubert", label, cmd, exp_dir, args.threads, done, total)
        elif key == "train":
            write_config_and_filelist(args, exp_dir, sr2, sr_num, fea_dim)
            pg = args.pretrain_g.strip()
            pd = args.pretrain_d.strip()
            if pg.lower() == "auto":
                prefix = "f0" if args.if_f0 == 1 else ""
                folder = "assets/pretrained_v2" if args.version == "v2" else "assets/pretrained"
                cand_g = f"{folder}/{prefix}G{sr2}.pth"
                pg = cand_g if os.path.isfile(cand_g) else ""
                if not pg:
                    log(f"提示：未找到官方底模 {cand_g}，本模型生成器将从头开始训练")
            if pd.lower() == "auto":
                prefix = "f0" if args.if_f0 == 1 else ""
                folder = "assets/pretrained_v2" if args.version == "v2" else "assets/pretrained"
                cand_d = f"{folder}/{prefix}D{sr2}.pth"
                pd = cand_d if os.path.isfile(cand_d) else ""
                if not pd:
                    log(f"提示：未找到官方底模 {cand_d}，本判别器将从头开始训练")
            log(f"预训练底模 G={'使用：'+pg if pg else '不使用（从零训练）'} | D={'使用：'+pd if pd else '不使用'}")
            entry_py = str(Path(__file__).resolve().parent / "train_official_entry.py")
            cmd = [py, "-u", entry_py, "--dataloader-workers", str(max(0, args.dataloader_workers)),
                   "-e", args.exp_name, "-sr", sr2,
                   "-bs", str(max(1, args.batch_size)), "-te", str(max(1, args.total_epoch)),
                   "-se", str(max(1, args.save_epoch)), "-l", str(args.if_latest), "-c", "0",
                   "-sw", str(args.save_every_weights), "-v", args.version,
                   "-pg", pg, "-pd", pd]
            run_stage("train", label, cmd, exp_dir, args.threads, done, total)
            weights_dir = Path("assets/weights")
            candidates = sorted(weights_dir.glob(f"{args.exp_name}*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
            if candidates:
                log("推理小权重已生成/更新（可直接到「模型」页或「AI翻唱」音色列表选用）：" + "、".join(p.name for p in candidates[:6]))
            else:
                log("提示：本次训练尚未到保存轮次（save_every_epoch），未产生可推理小权重；可调低“每几轮保存”或使用最后一轮检查点。")
        elif key == "index":
            cmd = [py, "-u", "-m", "train.train_index", "--experiment", args.exp_name,
                   "--version", args.version, "--output", "assets/indices",
                   "--workers", str(max(1, args.index_workers)), "--mode", "single", "--force"]
            run_stage("index", label, cmd, exp_dir, args.threads, done, total)
            materialize_indices(exp_dir, args.exp_name)

    log(f"全部所选官方训练阶段完成！总用时 {time.time()-t_all:.1f}s。产物目录 logs/{args.exp_name}，推理权重位于 assets/weights，索引位于 assets/indices。")
    print("TRAINING_RUNNER_DONE=1", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
