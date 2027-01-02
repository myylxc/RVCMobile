#!/usr/bin/env python3
"""Thread-configured launcher for official infer.cli (keeps official cli.py source untouched).

Preserves official behavior while configuring PyTorch threads, BLAS/FTZ CPU settings,
per-segment resume cache and per-segment playable WAV preview output.
"""
import os
import runpy
import sys
import warnings
from pathlib import Path

RVC_ROOT = Path("/opt/rvc/RVC")


def _write_preview_wav(path, arr, sr):
    import wave
    import numpy as np
    data = np.asarray(arr, dtype=np.float32).reshape(-1)
    pcm = np.clip(np.round(data * 32767.0), -32768, 32767).astype("<i2")
    tmp = str(path) + f".{os.getpid()}.tmp"
    with wave.open(tmp, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    os.replace(tmp, str(path))


def main():
    # Running a script by path sets sys.path[0] to the script directory, unlike -m.
    root_str = str(RVC_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    elif sys.path[0] != root_str:
        sys.path.remove(root_str)
        sys.path.insert(0, root_str)
    os.chdir(root_str)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except Exception:
            pass
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r".*subnormal.*", category=UserWarning)
    print(f"[RVC] 包装器就绪，进入官方 infer.cli（工作目录 {os.getcwd()}）", flush=True)

    try:
        n = int(os.environ.get("RVC_CPU_THREADS", "6"))
    except ValueError:
        n = 6
    n = max(1, min(64, n))
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("RVC_OPENBLAS_THREADS", "1")
    for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(n)
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    import time as _time
    import torch
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        torch.backends.mkldnn.enabled = True
        torch.set_flush_denormal(True)
        print(f"[RVC优化] OpenBLAS_NUM_THREADS={os.environ['OPENBLAS_NUM_THREADS']} | flush_denormal=开 | mkldnn={torch.backends.mkldnn.enabled}", flush=True)
    except Exception as _oe:
        print(f"[RVC优化] 部分优化未启用：{_oe}", flush=True)
    print(f"[RVC线程] PyTorch intra-op threads={torch.get_num_threads()} (requested {n})", flush=True)

    _seg_state = {"n": 0, "start_16k": 0.0, "meta": {}}
    try:
        from infer.vc.pipeline import Pipeline
        from infer.pitch import PitchExtractor

        _orig_f0 = Pipeline.get_f0
        def _wrapped_f0(self, x, f0_up_key):
            _seg_state["n"] += 1
            idx = _seg_state["n"]
            secs = (len(x) / 16000.0) if hasattr(x, "__len__") else 0
            t0 = _time.time()
            print(f"[分段 {idx}] 开始 F0 音高提取（片段 {secs:.1f}s）…", flush=True)
            r = _orig_f0(self, x, f0_up_key)
            print(f"[分段 {idx}] F0 完成，耗时 {_time.time() - t0:.1f}s", flush=True)
            return r
        Pipeline.get_f0 = _wrapped_f0

        _orig_vc = Pipeline.vc
        _cache_dir = os.environ.get("RVC_SEG_CACHE_DIR", "")
        _preview_dir = os.environ.get("RVC_SEG_PREVIEW_DIR", "")
        _synth_backend = os.environ.get("RVC_SYNTH_BACKEND", "pytorch").strip() or "pytorch"
        _onnx_model_path = os.environ.get("RVC_ONNX_MODEL", "").strip()
        _proxy_holder = {"net": None, "runner": None}

        class _OnnxNetGAdapter:
            """Matches official net_g.infer signature consumed by infer/vc/pipeline.py."""
            def __init__(self, runner):
                self.runner = runner
                import torch as _t
                self.device = _t.device("cpu")

            def infer(self, phone, phone_lengths, *args):
                if self.runner.if_f0:
                    pitch = args[0] if len(args) >= 1 else None
                    nsff0 = args[1] if len(args) >= 2 else None
                    sid = args[2] if len(args) >= 3 else 0
                    out = self.runner.infer(phone, pitch=pitch, nsff0=nsff0, sid=sid)
                else:
                    sid = args[0] if len(args) >= 1 else 0
                    out = self.runner.infer(phone, sid=sid)
                return (out,)

        def _get_onnx_proxy():
            if _proxy_holder["net"] is None:
                import sys as _sys
                if "/opt/rvc/scripts" not in _sys.path:
                    _sys.path.insert(0, "/opt/rvc/scripts")
                from onnx_synth_common import OnnxSynthRunner
                th_ort = max(1, int(os.environ.get("RVC_CPU_THREADS", str(n))))
                runner = OnnxSynthRunner(
                    _onnx_model_path, backend=_synth_backend, threads=th_ort,
                    host_port=int(os.environ.get("RVC_HOST_ORT_PORT", "0") or 0),
                    host_token=os.environ.get("RVC_HOST_ORT_TOKEN", ""),
                    log=lambda m: print(m, flush=True),
                    bucket_pad=(os.environ.get("RVC_ONNX_BUCKET_PAD", "0") == "1"),
                )
                _proxy_holder["runner"] = runner
                _proxy_holder["net"] = _OnnxNetGAdapter(runner)
                print(f"[加速后端] 声码器 ONNX 代理就绪（后端={_synth_backend}，tgt_sr={runner.tgt_sr}，if_f0={runner.if_f0}）", flush=True)
            return _proxy_holder["net"]

        def _wrapped_vc(self, *args, **kwargs):
            n_seg = _seg_state["n"]
            audio0 = args[3] if len(args) > 3 else kwargs.get("audio0")
            r = None
            cache_path = None
            if _cache_dir:
                try:
                    import hashlib
                    import numpy as np
                    ab = audio0.tobytes() if hasattr(audio0, "tobytes") else repr(audio0).encode()
                    key = hashlib.blake2b(ab, digest_size=12).hexdigest()
                    def _arr_hash(t):
                        if t is None:
                            return "none"
                        v = t.detach().cpu().numpy().tobytes() if hasattr(t, "detach") else str(t).encode()
                        return hashlib.blake2b(v, digest_size=6).hexdigest()
                    sid_k = str(args[2]) if len(args) > 2 else "0"
                    p_k = _arr_hash(args[4] if len(args) > 4 else None)
                    pf_k = _arr_hash(args[5] if len(args) > 5 else None)
                    idx_p = args[7] if len(args) > 7 else ""
                    idx_k = hashlib.blake2b(str(idx_p).encode(), digest_size=6).hexdigest() if idx_p else "noidx"
                    ir_k = str(round(float(args[9]), 4)) if len(args) > 9 and args[9] is not None else "0"
                    pr_k = str(round(float(args[11]), 4)) if len(args) > 11 and args[11] is not None else "0"
                    bk_tag = "".join(ch for ch in _synth_backend if ch.isalnum()) or "pytorch"
                    if os.environ.get("RVC_ONNX_BUCKET_PAD", "0") == "1":
                        bk_tag += "bp"
                    if os.environ.get("RVC_HUBERT_ONNX_GUEST", "").strip():
                        bk_tag += "hb"
                    cd = Path(_cache_dir)
                    cd.mkdir(parents=True, exist_ok=True)
                    cache_path = cd / f"{n_seg:04d}_{bk_tag}_{key}_{p_k}_{pf_k}_{idx_k}_{ir_k}_{pr_k}.npy"
                except Exception:
                    cache_path = None

            if cache_path is not None and cache_path.is_file():
                try:
                    import numpy as np
                    r = np.load(str(cache_path), allow_pickle=False)
                    print(f"[分段 {n_seg}] 命中断点缓存，直接复用已完成结果（秒过）", flush=True)
                except Exception as _ce:
                    print(f"[分段 {n_seg}] 缓存读取异常，重新计算本段：{_ce}", flush=True)
                    r = None

            if r is None:
                t0 = _time.time()
                use_args = args
                if _synth_backend in ("onnx_cpu", "onnx_qnn", "onnx_nnapi") and _onnx_model_path:
                    use_args = (args[0], _get_onnx_proxy()) + tuple(args[2:])
                    print(f"[分段 {max(1, n_seg)}] 开始 HuBERT 特征提取 + ONNX 声码器合成（{_synth_backend}）…", flush=True)
                else:
                    print(f"[分段 {max(1, n_seg)}] 开始 HuBERT 特征提取 + 声码器合成…", flush=True)
                r = _orig_vc(self, *use_args, **kwargs)
                dt = _time.time() - t0
                print(f"[分段 {max(1, n_seg)}] 本段合成完成，耗时 {dt:.1f}s", flush=True)
                if cache_path is not None:
                    try:
                        import numpy as np
                        tmp_np = str(cache_path)[:-4] + f".{os.getpid()}.tmp.npy"
                        np.save(tmp_np, r)
                        os.replace(tmp_np, str(cache_path))
                    except Exception as _we:
                        print(f"[分段 {n_seg}] 断点缓存写入失败（不影响推理）：{_we}", flush=True)

            # Export trimmed per-segment preview WAV immediately (segment audio minus 1s overlap pads).
            if _preview_dir:
                try:
                    import numpy as np
                    chunk_n = int(audio0.shape[0]) if hasattr(audio0, "shape") else len(audio0)
                    flat = np.asarray(r, dtype=np.float32).reshape(-1)
                    tgt_sr = int(round(len(flat) * (float(getattr(self, "sr", 16000)) / max(1, chunk_n))))
                    trim = int(tgt_sr)
                    seg_part = flat[trim:-trim] if (trim > 0 and len(flat) > 2 * trim) else flat
                    pd = Path(_preview_dir)
                    pd.mkdir(parents=True, exist_ok=True)
                    wav_path = pd / f"seg_{n_seg:04d}.wav"
                    _write_preview_wav(wav_path, seg_part, tgt_sr)
                    # Track exact original-timeline start of this trimmed segment for accompaniment alignment.
                    start_sec = max(0.0, float(_seg_state["start_16k"]) / 16000.0)
                    dur_sec = len(seg_part) / float(tgt_sr)
                    win_16k = float(getattr(self, "window", 160))
                    _seg_state["start_16k"] = float(_seg_state["start_16k"]) + (len(seg_part) * 16000.0 / float(tgt_sr)) - win_16k
                    _seg_state["meta"][int(n_seg)] = {
                        "seg": int(n_seg),
                        "start_sec": round(start_sec, 6),
                        "dur_sec": round(dur_sec, 6),
                        "frames": int(len(seg_part)),
                        "sr": int(tgt_sr),
                    }
                    import json as _json
                    meta_list = [_seg_state["meta"][k] for k in sorted(_seg_state["meta"].keys())]
                    meta_tmp = pd / f"seg_meta.{os.getpid()}.tmp"
                    meta_tmp.write_text(_json.dumps({"segments": meta_list}, ensure_ascii=False), encoding="utf-8")
                    os.replace(str(meta_tmp), str(pd / "seg_meta.json"))
                    print(f"[分段试听] 第 {n_seg} 段片段已生成（{dur_sec:.1f}s，原曲起点 {start_sec:.2f}s），可在分段试听列表点击播放", flush=True)
                except Exception as _pe:
                    print(f"[分段试听] 片段导出失败（不影响整首推理）：{_pe}", flush=True)
            return r
        Pipeline.vc = _wrapped_vc

        # Optional HuBERT ONNX acceleration switch (independent from vocoder backend).
        _hub_guest = os.environ.get("RVC_HUBERT_ONNX_GUEST", "").strip()
        if _hub_guest:
            try:
                import sys as _sys
                if "/opt/rvc/scripts" not in _sys.path:
                    _sys.path.insert(0, "/opt/rvc/scripts")
                import infer.vc.pipeline as _pipe_mod
                import infer.hubert as _hub_mod
                from onnx_synth_common import HubertOnnxRunner
                _orig_hub_extract = _pipe_mod.extract_hubert_features
                _hub_holder = {"runner": None, "disabled": False}
                _hub_ver = os.environ.get("RVC_HUBERT_ONNX_VERSION", "v2").strip() or "v2"
                _hub_backend = os.environ.get("RVC_HUBERT_ONNX_BACKEND", "cpu").strip() or "cpu"

                def _get_hub_runner():
                    if _hub_holder["runner"] is None:
                        _hub_holder["runner"] = HubertOnnxRunner(
                            host_onnx_path=os.environ.get("RVC_HUBERT_ONNX_HOST", "").strip(),
                            guest_onnx_path=_hub_guest,
                            version=_hub_ver, backend=_hub_backend,
                            host_port=int(os.environ.get("RVC_HOST_ORT_PORT", "0") or 0),
                            host_token=os.environ.get("RVC_HOST_ORT_TOKEN", ""),
                            threads=max(1, n), log=lambda m: print(m, flush=True),
                        )
                    return _hub_holder["runner"]

                def _wrapped_hubert_extract(model, source, version, padding_mask=None, *ha, **hk):
                    if not _hub_holder["disabled"]:
                        try:
                            return _get_hub_runner().features(source)
                        except Exception as _he:
                            _hub_holder["disabled"] = True
                            print(f"[加速开关] HuBERT ONNX 推理异常，已自动回退官方 PyTorch HuBERT（后续段不再重试 ONNX）：{_he}", flush=True)
                    return _orig_hub_extract(model, source, version, padding_mask, *ha, **hk)

                _pipe_mod.extract_hubert_features = _wrapped_hubert_extract
                _hub_mod.extract_hubert_features = _wrapped_hubert_extract
                print(f"[加速开关] HuBERT ONNX 特征提取开关已开启（版本 {_hub_ver}，桥后端 {_hub_backend}；失败自动回退 PyTorch）", flush=True)
            except Exception as _hie:
                print(f"[加速开关] HuBERT ONNX 初始化失败，保持官方 PyTorch HuBERT 不变：{_hie}", flush=True)

        _orig_run = PitchExtractor._run
        _first_done = {"v": False}
        def _wrapped_run(self, audio, streaming):
            t0 = _time.time()
            if not _first_done["v"]:
                print("[音高模块] 首次调用：正在加载 AstraF0 模型并初始化/编译 CPU 加速内核…", flush=True)
            r = _orig_run(self, audio, streaming)
            if not _first_done["v"]:
                _first_done["v"] = True
                print(f"[音高模块] 首次 F0 推理完成，耗时 {_time.time() - t0:.1f}s", flush=True)
            return r
        PitchExtractor._run = _wrapped_run
        print("[RVC] 分段/阶段进度监控、断点续算与逐段试听已就绪", flush=True)
    except Exception as _e:
        print(f"[RVC] 进度/试听钩子挂载跳过（不影响官方推理）：{_e}", flush=True)
    # Pure ONNX voice mode: --model points to a user-imported .onnx synthesizer (no .pth needed).
    _onnx_only_path = None
    for _i, _a in enumerate(sys.argv):
        if _a == "--model" and _i + 1 < len(sys.argv):
            _v = sys.argv[_i + 1]
            if _v.lower().endswith(".onnx"):
                _onnx_only_path = _v
            break
    if _onnx_only_path:
        from pathlib import Path as _Pth
        _p_cand = _Pth(_onnx_only_path)
        if not _p_cand.is_file() and (_Pth("/mnt/rvc/onnx_models") / _p_cand.name).is_file():
            _onnx_only_path = str((_Pth("/mnt/rvc/onnx_models") / _p_cand.name).resolve())
            for _i, _a in enumerate(sys.argv):
                if _a == "--model":
                    sys.argv[_i + 1] = _onnx_only_path
                    break
        _onnx_model_path = _onnx_only_path
        os.environ["RVC_ONNX_MODEL"] = _onnx_only_path
        if _synth_backend not in ("onnx_cpu", "onnx_qnn", "onnx_nnapi"):
            _synth_backend = "onnx_cpu"
            os.environ["RVC_SYNTH_BACKEND"] = "onnx_cpu"
        import json as _json
        print(f"[纯ONNX音色] 使用外部导入的 ONNX 音色合成器：{_onnx_model_path}（声码器后端 {_synth_backend}）", flush=True)
        import infer.cli as _cli_mod
        from infer.vc.modules import VC as _VC_cls

        def _resolve_onnx_model(value):
            cands = [
                _Pth(str(value)),
                _Pth("/mnt/rvc/onnx_models") / _Pth(str(value)).name,
            ]
            for c in cands:
                if c.is_file():
                    return c.resolve()
            raise FileNotFoundError(f"找不到纯 ONNX 音色模型文件：{value}")

        def _load_onnx_meta(model_path):
            meta_p = _Pth(str(model_path) + ".json")
            n_spk = 1
            if meta_p.is_file():
                try:
                    m = _json.loads(meta_p.read_text(encoding="utf-8"))
                    n_spk = max(1, int(m.get("n_speakers", 1)))
                except Exception:
                    pass
            return n_spk, []

        def _get_vc_onnx_only(self, model_name, *a, **kw):
            proxy = _get_onnx_proxy()
            runner = _proxy_holder.get("runner")
            self.net_g = proxy
            self.tgt_sr = int(getattr(runner, "tgt_sr", 48000) or 48000)
            self.if_f0 = 1 if bool(getattr(runner, "if_f0", True)) else 0
            self.version = str((getattr(runner, "meta", {}) or {}).get("version") or ("v1" if int(getattr(runner, "feat_dim", 768)) == 256 else "v2"))
            self.cpt = {}
            from infer.vc.pipeline import Pipeline as _Pipe
            self.pipeline = _Pipe(self.tgt_sr, self.config)
            if not hasattr(self, "hubert_model"):
                self.hubert_model = None
            print(f"[纯ONNX音色] 已挂载 ONNX 声码器到官方 VC 流程（tgt_sr={self.tgt_sr}, if_f0={self.if_f0}, version={self.version}）", flush=True)

        _cli_mod.resolve_model = _resolve_onnx_model
        _cli_mod.load_model_metadata = _load_onnx_meta
        _VC_cls.get_vc = _get_vc_onnx_only
        sys.argv[0] = "infer/cli.py"
        sys.exit(_cli_mod.main())

    sys.argv[0] = "infer/cli.py"
    runpy.run_module("infer.cli", run_name="__main__")


if __name__ == "__main__":
    main()
