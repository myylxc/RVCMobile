#!/usr/bin/env python3
"""Shared ONNX synthesizer export, local ORT inference and host QNN/NNAPI bridge client.

Design goals (verified on official RVC 48k v2 SynthesizerTrnMs768NSFsid):
- Exports official RVC `net_g.infer` full-length synthesis branch as ONE dynamic-length ONNX model.
- Uses only standard TorchScript opset-17 operators; bypasses `_add_onnxscript_fn` so PyTorch's C++
  exporter does NOT need the pip `onnx` package on the offline phone environment.
- Replaces `torch.randn_like` with an explicit `noise` input for deterministic, NPU-friendly graphs.
- Supports CPU (local onnxruntime in proot) or host Android ORT via socket bridge (QNN / NNAPI / CPU).
"""
import gc
import hashlib
import json
import math
import os
import socket
import struct
import time
from pathlib import Path

RVC_ROOT = Path("/opt/rvc/RVC")


def apply_dynamic_mha_patch():
    """Patch relative-position MultiHeadAttention methods so traced sequence length stays dynamic."""
    import math as _m
    import torch
    import torch.nn.functional as F
    from infer.module import attentions

    MHA = attentions.MultiHeadAttention

    def dyn_attention(self, query, key, value, mask=None):
        b, d, t_s = key.size()
        t_t = query.size(2)
        query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        scores = torch.matmul(query / _m.sqrt(self.k_channels), key.transpose(-2, -1))
        if self.window_size is not None:
            key_relative_embeddings = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = self._matmul_with_relative_keys(query / _m.sqrt(self.k_channels), key_relative_embeddings)
            scores_local = self._relative_position_to_absolute_position(rel_logits)
            scores = scores + scores_local
        if self.proximal_bias:
            scores = scores + self._attention_bias_proximal(t_t).to(device=scores.device, dtype=scores.dtype)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
            if self.block_length is not None:
                block_mask = torch.ones_like(scores).triu(-self.block_length).tril(self.block_length)
                scores = scores.masked_fill(block_mask == 0, -1e4)
        p_attn = F.softmax(scores, dim=-1)
        p_attn = self.drop(p_attn)
        output = torch.matmul(p_attn, value)
        if self.window_size is not None:
            relative_weights = self._absolute_position_to_relative_position(p_attn)
            value_relative_embeddings = self._get_relative_embeddings(self.emb_rel_v, t_s)
            output = output + self._matmul_with_relative_values(relative_weights, value_relative_embeddings)
        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return output, p_attn

    def dyn_get_rel_emb(self, relative_embeddings, length):
        w = self.window_size
        width = relative_embeddings.size(1)
        k = torch.arange(0, 2 * length - 1, device=relative_embeddings.device, dtype=torch.long)
        j = k + (w + 1 - length)
        valid = ((j >= 0) & (j < width)).to(relative_embeddings.dtype)
        jc = torch.clamp(j, 0, width - 1)
        gathered = torch.index_select(relative_embeddings, 1, jc)
        return gathered * valid.unsqueeze(0).unsqueeze(-1)

    def dyn_rel_to_abs(self, x):
        b, h, length, _ = x.size()
        pad1 = x.new_zeros((b, h, length, 1))
        x1 = torch.cat([x, pad1], dim=3).reshape(b, h, length * (2 * length))
        pad2 = x.new_zeros((b, h, length - 1))
        x2 = torch.cat([x1, pad2], dim=2)
        x3 = x2.reshape(b, h, length + 1, 2 * length - 1)
        return x3[:, :, 0:length, (length - 1):(2 * length - 1)]

    def dyn_abs_to_rel(self, x):
        b, h, length, _ = x.size()
        pad1 = x.new_zeros((b, h, length, length - 1))
        x1 = torch.cat([x, pad1], dim=3).reshape(b, h, length * (2 * length - 1))
        pad2 = x.new_zeros((b, h, length))
        x2 = torch.cat([pad2, x1], dim=2)
        x3 = x2.reshape(b, h, length, 2 * length)
        return x3[:, :, :, 1:]

    MHA.attention = dyn_attention
    MHA._get_relative_embeddings = dyn_get_rel_emb
    MHA._relative_position_to_absolute_position = dyn_rel_to_abs
    MHA._absolute_position_to_relative_position = dyn_abs_to_rel


def build_synthesizer_from_pth(pth_path):
    import torch
    from infer.module.commons import has_pitch_embedding
    from infer.module.models import (
        SynthesizerTrnMs256NSFsid,
        SynthesizerTrnMs256NSFsid_nono,
        SynthesizerTrnMs768NSFsid,
        SynthesizerTrnMs768NSFsid_nono,
    )

    cpt = torch.load(str(pth_path), map_location=torch.device("cpu"), weights_only=False)
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    if_f0 = has_pitch_embedding(cpt["weight"])
    version = cpt.get("version", "v1")
    if version == "v1":
        net_g = SynthesizerTrnMs256NSFsid(*cpt["config"], is_half=False) if if_f0 == 1 else SynthesizerTrnMs256NSFsid_nono(*cpt["config"])
    else:
        net_g = SynthesizerTrnMs768NSFsid(*cpt["config"], is_half=False) if if_f0 == 1 else SynthesizerTrnMs768NSFsid_nono(*cpt["config"])
    # enc_q is only needed for training; not used by infer()
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g = net_g.float().eval()
    net_g.remove_weight_norm()
    meta = {
        "if_f0": int(if_f0),
        "version": str(version),
        "feat_dim": int(cpt["weight"]["enc_p.emb_phone.weight"].shape[1]),
        "inter_channels": int(cpt["config"][2]),
        "tgt_sr": int(cpt["config"][-1]),
        "spk_num": int(cpt["weight"]["emb_g.weight"].shape[0]),
    }
    return net_g, cpt, meta


class _SynthF0Module(object):
    pass


def _make_wrapper_module(net_g, if_f0):
    import torch
    from torch import nn

    class _F0Wrap(nn.Module):
        def __init__(self, ng):
            super().__init__()
            self.net_g = ng

        def forward(self, phone, phone_lengths, pitch, nsff0, sid, noise, sine_noise, rand_ini):
            g = self.net_g.emb_g(sid.reshape(-1)).unsqueeze(-1)
            m_p, logs_p, x_mask = self.net_g.enc_p(phone, pitch, phone_lengths)
            z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
            z = self.net_g.flow(z_p, x_mask, g=g, reverse=True)
            orig_randn, orig_rand = torch.randn_like, torch.rand
            torch.randn_like = lambda _x: sine_noise
            torch.rand = lambda *shape, **kw: rand_ini
            try:
                o = self.net_g.dec(z * x_mask, nsff0, g=g, n_res=None)
            finally:
                torch.randn_like, torch.rand = orig_randn, orig_rand
            return o

    class _NonoWrap(nn.Module):
        def __init__(self, ng):
            super().__init__()
            self.net_g = ng

        def forward(self, phone, phone_lengths, sid, noise):
            g = self.net_g.emb_g(sid.reshape(-1)).unsqueeze(-1)
            m_p, logs_p, x_mask = self.net_g.enc_p(phone, None, phone_lengths)
            z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
            z = self.net_g.flow(z_p, x_mask, g=g, reverse=True)
            return self.net_g.dec(z * x_mask, g=g, n_res=None)

    return _F0Wrap(net_g) if if_f0 else _NonoWrap(net_g)


def export_pth_to_onnx(pth_path, out_path, rvc_root=None, log=print):
    import sys
    import torch
    from torch.onnx._internal import onnx_proto_utils

    if rvc_root and str(rvc_root) not in sys.path:
        sys.path.insert(0, str(rvc_root))

    pth = Path(pth_path).resolve()
    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    log(f"[ONNX转换] 加载音色模型：{pth.name}（{pth.stat().st_size / 1048576.0:.1f} MB）")
    apply_dynamic_mha_patch()
    net_g, cpt, meta = build_synthesizer_from_pth(pth)
    if_f0 = meta["if_f0"] == 1
    ic = meta["inter_channels"]
    t_trace = 200
    torch.manual_seed(1234)
    phone = torch.randn(1, t_trace, meta["feat_dim"])
    lengths = torch.tensor([t_trace], dtype=torch.long)
    sid = torch.tensor([0], dtype=torch.long)
    noise = torch.randn(1, ic, t_trace)
    upp = meta["tgt_sr"] // 100
    has_nsf = hasattr(net_g.dec, "m_source")
    sin_dim = int(net_g.dec.m_source.l_sin_gen.dim) if has_nsf else 0
    if if_f0:
        wrapper = _make_wrapper_module(net_g, True)
        sine_noise = torch.randn(1, t_trace * upp, sin_dim)
        rand_ini = torch.rand(1, 1, sin_dim)
        args = (phone, lengths, torch.randint(20, 100, (1, t_trace), dtype=torch.long), torch.full((1, t_trace), 220.0), sid, noise, sine_noise, rand_ini)
        input_names = ["phone", "phone_lengths", "pitch", "nsff0", "sid", "noise", "sine_noise", "rand_ini"]
        dynamic_axes = {"phone": {1: "frames"}, "pitch": {1: "frames"}, "nsff0": {1: "frames"}, "noise": {2: "frames"}, "sine_noise": {1: "samples"}, "audio": {2: "samples"}}
    else:
        wrapper = _make_wrapper_module(net_g, False)
        sine_noise = torch.zeros(1, 1, 1)
        rand_ini = torch.zeros(1, 1, 1)
        args = (phone, lengths, sid, noise)
        input_names = ["phone", "phone_lengths", "sid", "noise"]
        dynamic_axes = {"phone": {1: "frames"}, "noise": {2: "frames"}, "audio": {2: "samples"}}
    wrapper.eval()
    tmp_out = str(out) + ".exporting"
    t0 = time.time()
    log("[ONNX转换] 正在追踪并导出图（opset 17，使用 PyTorch 内置 C++ 校验，无需联网装包）…")
    orig_add = onnx_proto_utils._add_onnxscript_fn
    onnx_proto_utils._add_onnxscript_fn = lambda proto, custom_opsets: proto
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper, args, tmp_out,
                input_names=input_names, output_names=["audio"],
                dynamic_axes=dynamic_axes, opset_version=17,
            )
    finally:
        onnx_proto_utils._add_onnxscript_fn = orig_add

    # Free PyTorch weights BEFORE loading ORT session to stay well below phone RAM limit.
    del wrapper, net_g, cpt, args, phone, lengths, noise, sine_noise, rand_ini
    gc.collect()

    log("[ONNX转换] 正在用 ONNX Runtime 试跑校验图完整性…")
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(tmp_out, sess_options=so, providers=["CPUExecutionProvider"])
    vt = 32
    feed = {
        "phone": torch.zeros(1, vt, meta["feat_dim"]).numpy(),
        "phone_lengths": torch.tensor([vt], dtype=torch.long).numpy(),
        "sid": torch.tensor([0], dtype=torch.long).numpy(),
        "noise": torch.zeros(1, ic, vt).numpy(),
    }
    if if_f0:
        feed["sine_noise"] = torch.zeros(1, vt * (meta["tgt_sr"] // 100), int(sin_dim)).numpy()
        feed["rand_ini"] = torch.zeros(1, 1, int(sin_dim)).numpy()
        feed["pitch"] = torch.full((1, vt), 30, dtype=torch.long).numpy()
        feed["nsff0"] = torch.full((1, vt), 220.0, dtype=torch.float32).numpy()
    vo = sess.run(None, feed)[0]
    expected_samples = vt * (meta["tgt_sr"] // 100)
    del sess
    gc.collect()
    if vo.shape[-1] != expected_samples:
        try:
            os.remove(tmp_out)
        except OSError:
            pass
        raise RuntimeError(f"ONNX 自检输出长度异常：{vo.shape}，预期末尾 {expected_samples}")
    os.replace(tmp_out, str(out))

    h = hashlib.sha256()
    with open(pth, "rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    meta_out = dict(meta)
    meta_out.update({
        "pth_name": pth.name,
        "pth_size": int(pth.stat().st_size),
        "pth_sha256": h.hexdigest(),
        "exported_at": int(time.time()),
        "onnx_bytes": int(out.stat().st_size),
        "sin_dim": int(sin_dim),
        "verify_seconds": round(time.time() - t0, 2),
    })
    meta_path = str(out) + ".json"
    mtmp = meta_path + ".tmp"
    Path(mtmp).write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(mtmp, meta_path)
    log(f"[ONNX转换] 完成并通过自检：{out.name}（{out.stat().st_size / 1048576.0:.1f} MB，采样率 {meta['tgt_sr']}，用时 {meta_out['verify_seconds']}s）")
    return str(out)


# --- Socket protocol helpers for host Java ORT bridge ---
def _send_all(sock, b):
    sock.sendall(b)


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("宿主加速引擎连接已断开")
        buf.extend(chunk)
    return bytes(buf)


def _write_str(sock, s):
    b = str(s).encode("utf-8")
    _send_all(sock, struct.pack(">i", len(b)) + b)


def _read_str(sock):
    n = struct.unpack(">i", _recv_exact(sock, 4))[0]
    if n < 0 or n > 65536:
        raise ValueError(f"非法字符串长度 {n}")
    return _recv_exact(sock, n).decode("utf-8", errors="replace") if n else ""


class HostOrtClient:
    """Talks to Android host OrtBridgeServer over 127.0.0.1 TCP."""

    def __init__(self, port, token, onnx_host_path, backend="qnn", log=print, label="声码器"):
        self.port = int(port)
        self.token = str(token)
        self.path = str(onnx_host_path)
        self.backend = str(backend)
        self.log = log
        self.label = label
        self.sock = None
        self.last_note = None

    def _connect(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=240)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # Java OrtBridge authenticates ONCE per connection at handshake, then loops on op frames.
        _write_str(s, self.token)
        self.sock = s
        return s

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def run(self, feeds):
        import numpy as np
        last_err = None
        for attempt in (1, 2):
            try:
                if self.sock is None:
                    self._connect()
                s = self.sock
                _write_str(s, "synth")
                _write_str(s, self.path)
                _write_str(s, self.backend)
                _send_all(s, struct.pack(">i", len(feeds)))
                for name, arr in feeds.items():
                    a = np.asarray(arr)
                    dtype_code = 0 if a.dtype == np.float32 else 1
                    b = a.tobytes(order="C")
                    _write_str(s, name)
                    _send_all(s, struct.pack(">ii", dtype_code, a.ndim))
                    for d in a.shape:
                        _send_all(s, struct.pack(">q", int(d)))
                    _send_all(s, struct.pack(">i", len(b)))
                    _send_all(s, b)
                status = struct.unpack(">i", _recv_exact(s, 4))[0]
                used = _read_str(s)
                note = _read_str(s)
                if status != 0:
                    raise RuntimeError(f"宿主推理引擎报错：{note or used}")
                n = struct.unpack(">i", _recv_exact(s, 4))[0]
                raw = _recv_exact(s, n) if n else b""
                out = np.frombuffer(raw, dtype="<f4").copy()
                if used != self.backend or note:
                    cur_note = f"{used}|{note}"
                    if cur_note != self.last_note:
                        self.last_note = cur_note
                        self.log(f"[加速后端] 本次{self.label}实际执行后端：{used}" + (f"（{note}）" if note else ""))
                return out
            except Exception as e:
                self.close()
                last_err = e
                time.sleep(0.3)
        raise RuntimeError(f"连接宿主加速引擎失败：{last_err}")


class OnnxSynthRunner:
    """Uniform synthesizer inference used by both offline rvc_cli_threaded.py and realtime mode A."""

    def __init__(self, onnx_path, backend="onnx_cpu", threads=8, host_port=0, host_token="",
                 host_dir_prefix="/mnt/rvc", log=print, bucket_pad=False):
        if onnx_path is None or not str(onnx_path).strip():
            raise ValueError("未指定有效的 ONNX 合成器模型路径（--onnx-model 为空，请检查是否已传入已转换的 .onnx 路径）")
        self.onnx_path = str(onnx_path).strip()
        self.backend = str(backend or "onnx_cpu")
        self.threads = max(1, int(threads or 8))
        self.host_port = int(host_port or 0)
        self.host_token = str(host_token or "")
        self.host_dir_prefix = host_dir_prefix
        self.log = log
        self._lock = __import__("threading").Lock()

        mp = Path(self.onnx_path + ".json")
        self.meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {
            "if_f0": 1, "feat_dim": 768, "inter_channels": 192, "tgt_sr": 48000, "sin_dim": 1
        }
        self._meta_explicit = set(self.meta.keys()) if mp.is_file() else set()
        self.if_f0 = int(self.meta.get("if_f0", 1)) == 1
        self.feat_dim = int(self.meta.get("feat_dim", 768))
        self.ic = int(self.meta.get("inter_channels", 192))
        self.tgt_sr = int(self.meta.get("tgt_sr", 48000))
        self.sin_dim = int(self.meta.get("sin_dim", 1))
        self._input_names = None
        self.bucket_pad = bool(bucket_pad)
        if self.bucket_pad:
            self.log("[加速开关] ONNX 声码器定长桶补齐已开启（步长 200 帧=2.0 秒，输出裁回原长）")
        self._rng = __import__("numpy").random.default_rng(2026)
        self._noise_fn = None
        self._sess = None
        self._client = None

        if self.backend in ("onnx_qnn", "onnx_nnapi"):
            # Translate guest /mnt/rvc/... to host absolute path (explicit env overrides path mapping).
            self._host_path = os.environ.get("RVC_HOST_ONNX_PATH", "") or self._resolve_host_path(self.onnx_path, os.environ.get("RVC_HOST_SHARED_DIR", ""))
            if not self.host_port:
                raise ValueError("选择宿主 QNN/NNAPI 加速时必须提供宿主桥端口")
            mode = "qnn" if self.backend == "onnx_qnn" else "nnapi"
            self._client = HostOrtClient(self.host_port, self.host_token, self._host_path, mode, log=self.log)
            self.log(f"[加速后端] 已配置宿主 {mode.upper()} 桥接器（首次推理时初始化会话）")
        else:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = self.threads
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(self.onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
            self._input_names = [inp.name for inp in self._sess.get_inputs()]
            # Adapt to imported external ONNX models whose signature differs from our exported graph:
            # infer feat_dim from phone input static last dim, pitch presence, and NSF noise inputs.
            for cand in ("phone", "x", "input"):
                if cand in self._input_names:
                    for inp in self._sess.get_inputs():
                        if inp.name == cand and len(inp.shape) >= 2:
                            ld = inp.shape[-1]
                            if isinstance(ld, int) and ld in (256, 768):
                                self.feat_dim = ld
                                self.meta["feat_dim"] = ld
                                if "version" not in self._meta_explicit:
                                    self.meta["version"] = "v1" if ld == 256 else "v2"
                    break
            if "if_f0" not in self._meta_explicit or self.meta.get("imported_external"):
                self.if_f0 = 1 if any(k in self._input_names for k in ("pitch", "nsff0", "pitchf", "pitch_int")) else 0
                self.meta["if_f0"] = self.if_f0
            if "sin_dim" not in self._meta_explicit:
                self.sin_dim = 1 if ("sine_noise" in self._input_names or "rand_ini" in self._input_names) else 0
                self.meta["sin_dim"] = self.sin_dim
            self.log(f"[加速后端] 已加载 ONNX Runtime CPU 合成器会话（线程 {self.threads}，输入节点 {len(self._input_names)} 个，feat_dim={self.feat_dim}, if_f0={self.if_f0}, tgt_sr={self.tgt_sr}）")

    def _build_local_feeds(self, feeds, pf, pff, phone, pitch, nsff0, lengths, sid_np, p):
        """Map canonical tensors onto the exact input names declared by the loaded ONNX graph."""
        if not self._input_names:
            return feeds
        pool = dict(feeds)
        pool["x"] = pool["phone"]
        pool["x_lengths"] = lengths
        pool["input_lengths"] = lengths
        pool["ds"] = sid_np
        pool["spk"] = sid_np
        pitch_keys = ("pitch", "pitch_int", "nsff0", "pitchf", "pitch_float", "f0")
        if any(k in self._input_names for k in pitch_keys) and pf is None and pitch is not None and nsff0 is not None:
            import numpy as np, torch as _t
            T = p.shape[1]
            pf = pitch.detach().cpu().numpy().astype(np.int64) if _t.is_tensor(pitch) else np.asarray(pitch, dtype=np.int64)
            if pf.ndim == 1: pf = pf[None, ...]
            pf = np.ascontiguousarray(pf[:, :T])
            pff = nsff0.detach().cpu().numpy().astype(np.float32) if _t.is_tensor(nsff0) else np.asarray(nsff0, dtype=np.float32)
            if pff.ndim == 1: pff = pff[None, ...]
            pff = np.ascontiguousarray(pff[:, :T])
        if pf is not None and pff is not None:
            pool.setdefault("pitch", pf)
            pool["pitch_int"] = pf
            pool["pitchf"] = pff
            pool["pitch_float"] = pff
            pool.setdefault("nsff0", pff)
            pool["f0"] = pff
        out = {k: pool[k] for k in self._input_names if k in pool}
        missing = [k for k in self._input_names if k not in out]
        if missing:
            raise RuntimeError(f"ONNX 合成器存在未适配的输入节点 {missing}（全部输入节点为 {self._input_names}）")
        return out

    @staticmethod
    def _resolve_host_path(guest_path, host_shared_dir):
        p = str(guest_path)
        if p.startswith("/mnt/rvc/") and host_shared_dir:
            return host_shared_dir.rstrip("/") + "/" + p[len("/mnt/rvc/"):]
        return p

    def infer(self, phone, pitch=None, nsff0=None, sid=0):
        import numpy as np
        import torch
        p = phone.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(phone) else np.asarray(phone, dtype=np.float32)
        if p.ndim == 2:
            p = p[None, ...]
        T_real = int(p.shape[1])
        pad_frames = 0
        if self.bucket_pad and T_real > 0:
            t_bucket = max(200, ((T_real + 199) // 200) * 200)
            if t_bucket > T_real:
                pad_frames = t_bucket - T_real
                p = np.pad(p, ((0, 0), (0, pad_frames), (0, 0)), mode="constant")
        T = int(p.shape[1])
        lengths = np.asarray([T_real], dtype=np.int64)
        if torch.is_tensor(sid):
            sid_np = sid.detach().cpu().numpy().astype(np.int64).reshape(-1)[:1]
        else:
            sid_np = np.asarray([int(sid)], dtype=np.int64)
        if self._noise_fn is not None:
            noise = np.asarray(self._noise_fn((1, self.ic, T)), dtype=np.float32)
        else:
            noise = self._rng.standard_normal((1, self.ic, T)).astype(np.float32)
        feeds = {"phone": np.ascontiguousarray(p), "phone_lengths": lengths, "sid": sid_np, "noise": noise}
        sdim = int(self.meta.get("sin_dim", 0))
        if sdim > 0:
            if self._noise_fn is not None:
                sine_noise = np.asarray(self._noise_fn((1, T * (self.tgt_sr // 100), sdim)), dtype=np.float32)
                rand_ini = np.asarray(self._noise_fn(("rand_ini", (1, 1, sdim))), dtype=np.float32)
            else:
                sine_noise = self._rng.standard_normal((1, T * (self.tgt_sr // 100), sdim)).astype(np.float32)
                rand_ini = self._rng.random((1, 1, sdim)).astype(np.float32)
            feeds["sine_noise"] = sine_noise
            feeds["rand_ini"] = rand_ini
        if self.if_f0:
            pf = pitch.detach().cpu().numpy().astype(np.int64) if torch.is_tensor(pitch) else np.asarray(pitch, dtype=np.int64)
            if pf.ndim == 1:
                pf = pf[None, ...]
            pf = pf[:, :T]
            pff = nsff0.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(nsff0) else np.asarray(nsff0, dtype=np.float32)
            if pff.ndim == 1:
                pff = pff[None, ...]
            pff = pff[:, :T]
            if pad_frames > 0:
                pf = np.pad(pf, ((0, 0), (0, T - pf.shape[1])), mode="constant")
                pff = np.pad(pff, ((0, 0), (0, T - pff.shape[1])), mode="edge")
            feeds["pitch"] = np.ascontiguousarray(pf)
            feeds["nsff0"] = np.ascontiguousarray(pff)
        with self._lock:
            if self._sess is not None:
                run_feeds = self._build_local_feeds(feeds, pf if self.if_f0 else None, pff if self.if_f0 else None, phone, pitch, nsff0, lengths, sid_np, p)
                out = self._sess.run(None, run_feeds)[0]
            else:
                out = self._client.run(feeds).reshape(1, 1, -1)
        if pad_frames > 0 and T_real > 0:
            keep = int(T_real * (self.tgt_sr // 100))
            out = np.asarray(out)[..., :keep]
        # Return torch tensor shaped [1, 1, S] matching net_g.infer(...)[0]
        if torch.is_tensor(phone):
            return torch.from_numpy(np.asarray(out, dtype=np.float32).reshape(1, 1, -1)).to(device=phone.device)
        return torch.from_numpy(np.asarray(out, dtype=np.float32).reshape(1, 1, -1))


class HubertOnnxRunner:
    """HuBERT feature extractor via host ORT bridge (or local ORT fallback).
    Input: float32 waveform [1, N] (16 kHz); Output: torch float tensor [1, F, D].
    """
    def __init__(self, host_onnx_path="", guest_onnx_path="", version="v2",
                 backend="cpu", host_port=0, host_token="", threads=4, log=print):
        self.version = version
        self.feat_dim = 256 if version == "v1" else 768
        self.log = log
        self.client = None
        self.sess = None
        if host_port and host_onnx_path:
            self.client = HostOrtClient(host_port, host_token, host_onnx_path,
                                        backend=backend, log=log, label="HuBERT 特征提取")
            self.log(f"[加速开关] HuBERT ONNX 代理已启用：宿主桥后端={backend}")
        else:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, int(threads))
            so.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(guest_onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
            self.log(f"[加速开关] HuBERT ONNX 使用本地 ORT CPU：{guest_onnx_path}")

    def features(self, source):
        import numpy as np
        import torch
        arr = source.detach().float().cpu().numpy() if hasattr(source, "detach") else np.asarray(source)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        out = self.client.run({"input_values": arr}) if self.client is not None else self.sess.run(None, {"input_values": arr})[0]
        out = np.asarray(out, dtype=np.float32)
        if out.size % self.feat_dim != 0:
            raise RuntimeError(f"HuBERT ONNX 输出大小 {out.size} 与特征维度 {self.feat_dim} 不匹配")
        frames = out.size // self.feat_dim
        dev = source.device if torch.is_tensor(source) else torch.device("cpu")
        return torch.from_numpy(out.reshape(1, frames, self.feat_dim)).to(device=dev)
