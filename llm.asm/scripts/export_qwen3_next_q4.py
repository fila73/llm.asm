#!/usr/bin/env python3
"""
Streaming HuggingFace / local safetensors exporter for .asmbin v4 (Qwen3-Next):
  - Supports Qwen/Qwen3-Next-80B-A3B-Instruct (hybrid Gated DeltaNet + Gated Full Attention + Sparse MoE + Shared Expert)
  - Supports Q4_0 / Q8_0 (FP16 scales), untied lm_head, FP16 KV-cache flag, configurable in_proj_ba quant (F32 default)
  - Pure Python + NumPy (NO PyTorch / transformers required!)
  - Multi-threaded shard quantization + 1-shard background prefetch with curl retries & bounded RAM/disk usage
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import numpy as np

MAGIC = b"ASML"
VERSION_V4 = 4

FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
FLAG_Q4_0 = 8
FLAG_NORM_TOPK_PROB = 16
FLAG_MOE = 32
FLAG_LM_HEAD_Q8 = 64
FLAG_EMB_Q8 = 128
FLAG_KV_FP16 = 256
FLAG_HYBRID_DELTANET = 512
FLAG_SHARED_EXPERT = 1024
FLAG_ATTN_GATE = 2048
FLAG_RMSNORM_PREADDED = 4096

LAYER_TYPE_LINEAR_ATTN = 0
LAYER_TYPE_FULL_ATTN = 1

BA_QUANT_MAP = {
    "f32": 0,
    "q8_0": 1,
    "q4_0": 2,
}

HEADER_V4_SIZE = 256
HEADER_V4_FMT = "<4sIIIIIIIIIffIIIIQQQQQQQIIIIIIIIIIQQI76s"
TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15


def align64(n: int) -> int:
    return (n + 63) & ~63


def row_stride(cols: int, quant: str) -> int:
    if quant == "f32":
        return cols * 4
    assert cols % 32 == 0, f"K={cols} must be a multiple of 32"
    if quant == "q4_0":
        return (cols >> 1) + (cols >> 4)
    if quant == "q8_0":
        return cols + (cols >> 4)
    raise ValueError(f"Unsupported quant: {quant}")


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def load_safetensors_header(f):
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len))
    data_offset = 8 + hdr_len
    return hdr, data_offset


def decode_tensor_f32(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def quantize_matrix_q8_0_row_split(w: np.ndarray) -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q8_0 (FP16 scales)."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    scale_f16 = scale_f32.astype(np.float16)
    scale_eff = scale_f16.astype(np.float32)
    inv_scale = np.where(scale_eff != 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
    s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    row_packed = np.concatenate([q.reshape(M, K).view(np.uint8), s_bytes], axis=1)
    return row_packed.tobytes()


def quantize_matrix_q4_0_row_split(w: np.ndarray) -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q4_0 (FP16 scales)."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    idx = np.argmax(np.abs(blocks), axis=2, keepdims=True)
    max_s = np.take_along_axis(blocks, idx, axis=2)[:, :, 0]
    scale_f32 = np.where(max_s != 0.0, max_s / np.float32(-8.0), np.float32(0.0)).astype(np.float32)
    scale_f16 = scale_f32.astype(np.float16)
    scale_eff = scale_f16.astype(np.float32)
    inv_scale = np.where(scale_eff != 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -8, 7).astype(np.int16)
    u = (q + 8).astype(np.uint8)
    packed = (u[:, :, :16] | (u[:, :, 16:] << 4)).reshape(M, K // 2)
    s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    row_packed = np.concatenate([packed, s_bytes], axis=1)
    return row_packed.tobytes()


def reorder_qkvz_hf_to_v4(
    w_hf: np.ndarray, lin_kh: int, lin_kd: int, lin_vh: int, lin_vd: int
) -> np.ndarray:
    """Reorder HF [lin_kh, 2*lin_kd + 2*v_per_k*lin_vd, dim] into contiguous [Q, K, V, Z]."""
    v_per_k = lin_vh // lin_kh
    dim = w_hf.shape[1]
    g = w_hf.reshape(lin_kh, 2 * lin_kd + 2 * v_per_k * lin_vd, dim)
    wq = g[:, :lin_kd, :].reshape(lin_kh * lin_kd, dim)
    wk = g[:, lin_kd : 2 * lin_kd, :].reshape(lin_kh * lin_kd, dim)
    wv = g[:, 2 * lin_kd : 2 * lin_kd + v_per_k * lin_vd, :].reshape(lin_vh * lin_vd, dim)
    wz = g[:, 2 * lin_kd + v_per_k * lin_vd :, :].reshape(lin_vh * lin_vd, dim)
    return np.ascontiguousarray(np.concatenate([wq, wk, wv, wz], axis=0))


def reorder_ba_hf_to_v4(w_hf: np.ndarray, lin_kh: int, lin_vh: int) -> np.ndarray:
    """Reorder HF [lin_kh, 2*v_per_k, dim] into contiguous [B, A]."""
    v_per_k = lin_vh // lin_kh
    dim = w_hf.shape[1]
    g = w_hf.reshape(lin_kh, 2 * v_per_k, dim)
    wb = g[:, :v_per_k, :].reshape(lin_vh, dim)
    wa = g[:, v_per_k:, :].reshape(lin_vh, dim)
    return np.ascontiguousarray(np.concatenate([wb, wa], axis=0))


def reorder_q_gate_hf_to_v4(w_hf: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    """Reorder HF [n_heads, 2, head_dim, dim] into contiguous [Q, Gate]."""
    dim = w_hf.shape[1]
    g = w_hf.reshape(n_heads, 2, head_dim, dim)
    wq = g[:, 0, :, :].reshape(n_heads * head_dim, dim)
    wg = g[:, 1, :, :].reshape(n_heads * head_dim, dim)
    return np.ascontiguousarray(np.concatenate([wq, wg], axis=0))


def build_tokenizer_blob(tj: dict, vocab_size: int) -> bytes:
    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    byte_to_tok = np.array([vocab[b2u[b]] for b in range(256)], dtype=np.uint32)

    tok_raw = [b""] * vocab_size
    for piece, tid in vocab.items():
        if tid < vocab_size:
            tok_raw[tid] = bytes(u2b[ch] for ch in piece)
    for at in added_tokens:
        tid = at["id"]
        if tid < vocab_size:
            tok_raw[tid] = at["content"].encode("utf-8")

    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_raw[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    ht_keys = np.zeros(HT_SIZE, dtype=np.uint64)
    ht_merged = np.zeros(HT_SIZE, dtype=np.uint32)
    ht_rank = np.full(HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)

    max_probe = 0
    total_probes = 0
    n_inserted = 0
    for rank, m in enumerate(merges):
        if isinstance(m, list):
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ")
        if a not in vocab or b not in vocab or (a + b) not in vocab:
            continue
        ia = vocab[a]
        ib = vocab[b]
        ic = vocab[a + b]
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        probes = 1
        while ht_rank[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
            probes += 1
        ht_keys[slot] = key
        ht_merged[slot] = ic
        ht_rank[slot] = rank
        total_probes += probes
        n_inserted += 1
        if probes > max_probe:
            max_probe = probes

    avg_probe = total_probes / max(1, n_inserted)
    print(
        f"Tokenizer: {n_inserted} merges in {HT_SIZE} slots "
        f"(load={n_inserted/HT_SIZE:.3f}, avg_probe={avg_probe:.2f}, max_probe={max_probe}), "
        f"tok_bytes={len(tok_bytes):,} B",
        flush=True,
    )

    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.empty(HT_SIZE, dtype=ht_dtype)
    ht_arr["key"] = ht_keys
    ht_arr["merged_id"] = ht_merged
    ht_arr["rank"] = ht_rank
    ht_bytes = ht_arr.tobytes()

    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQ",
        buf,
        0,
        off_byte_to_tok,
        off_tok_offsets,
        off_tok_bytes,
        off_merge_ht,
    )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


def hf_headers():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def hf_url(repo: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def _download_with_retry(
    url: str,
    dst_path: str,
    headers: dict[str, str],
    required: bool = True,
    max_retries: int = 3,
    backoff_base: float = 2.0,
    connect_timeout: int = 30,
    speed_time: int = 60,
    speed_limit: int = 1024,
) -> bool:
    """Download URL to dst_path using curl (with urllib fallback) and retries with backoff.

    Returns True on success, False if required=False and server returned HTTP 404.
    """
    curl_bin = shutil.which("curl")
    part_path = f"{dst_path}.part"
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            if curl_bin:
                cmd = [
                    curl_bin,
                    "-sSL",
                    "--connect-timeout",
                    str(connect_timeout),
                    "--speed-time",
                    str(speed_time),
                    "--speed-limit",
                    str(speed_limit),
                    "-o",
                    part_path,
                    "-w",
                    "%{http_code}",
                ]
                for hk, hv in headers.items():
                    cmd.extend(["-H", f"{hk}: {hv}"])
                cmd.append(url)
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    stderr_msg = (proc.stderr or "").strip()
                    raise RuntimeError(f"curl exit {proc.returncode}: {stderr_msg}")
                code_str = (proc.stdout or "").strip()
                status = int(code_str) if code_str.isdigit() else 0
                if status == 404 and not required:
                    if os.path.exists(part_path):
                        os.unlink(part_path)
                    return False
                if status == 404:
                    raise FileNotFoundError(f"HTTP 404 for {url}")
                if status < 200 or status >= 300:
                    raise RuntimeError(f"HTTP {status} for {url}")
                os.replace(part_path, dst_path)
                return True
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=max(connect_timeout, speed_time)) as resp:
                    status = getattr(resp, "status", 200)
                    if status == 404 and not required:
                        return False
                    with open(part_path, "wb") as f:
                        while True:
                            chunk = resp.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                os.replace(part_path, dst_path)
                return True
        except urllib.error.HTTPError as exc:
            if os.path.exists(part_path):
                os.unlink(part_path)
            if exc.code == 404 and not required:
                return False
            if exc.code == 404:
                raise FileNotFoundError(f"HTTP 404 for {url}") from exc
            last_err = exc
        except FileNotFoundError:
            if os.path.exists(part_path):
                os.unlink(part_path)
            raise
        except Exception as exc:
            if os.path.exists(part_path):
                os.unlink(part_path)
            last_err = exc

        if attempt < max_retries:
            wait_s = backoff_base * (2**attempt)
            print(
                f"  [retry {attempt + 1}/{max_retries}] download failed for {os.path.basename(url)} "
                f"({last_err}); sleeping {wait_s:.1f}s...",
                flush=True,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to download {url} after {max_retries + 1} attempts: {last_err}")


def hf_download_json(
    repo: str,
    revision: str,
    filename: str,
    required: bool = True,
    max_retries: int = 3,
    backoff_base: float = 2.0,
):
    url = hf_url(repo, revision, filename)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = tf.name
    try:
        ok = _download_with_retry(
            url,
            tmp_path,
            hf_headers(),
            required=required,
            max_retries=max_retries,
            backoff_base=backoff_base,
        )
        if not ok:
            return None
        with open(tmp_path, "r", encoding="utf-8") as f:
            return json.load(f)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def hf_download_file(
    repo: str,
    revision: str,
    filename: str,
    dst_path: str,
    max_retries: int = 3,
    backoff_base: float = 2.0,
):
    url = hf_url(repo, revision, filename)
    _download_with_retry(
        url,
        dst_path,
        hf_headers(),
        required=True,
        max_retries=max_retries,
        backoff_base=backoff_base,
    )


def _resolve_layer_types(cfg: dict, n_layers: int, full_attn_interval: int) -> list[int]:
    raw = cfg.get("layer_types")
    if isinstance(raw, list) and len(raw) == n_layers:
        out = []
        for entry in raw:
            if entry in (LAYER_TYPE_LINEAR_ATTN, "linear_attention"):
                out.append(LAYER_TYPE_LINEAR_ATTN)
            elif entry in (LAYER_TYPE_FULL_ATTN, "full_attention"):
                out.append(LAYER_TYPE_FULL_ATTN)
            else:
                raise ValueError(f"Unsupported layer_types entry: {entry!r}")
        return out
    return [
        LAYER_TYPE_LINEAR_ATTN if bool((i + 1) % full_attn_interval) else LAYER_TYPE_FULL_ATTN
        for i in range(n_layers)
    ]


def _resolve_eos(cfg: dict) -> tuple[int, int]:
    eos_cfg = cfg.get("eos_token_id", [151645, 151643])
    if isinstance(eos_cfg, list):
        eos_1 = int(eos_cfg[0]) if len(eos_cfg) > 0 else 151645
        eos_2 = int(eos_cfg[1]) if len(eos_cfg) > 1 else int(cfg.get("bos_token_id", 151643))
        return eos_1, eos_2
    eos_1 = int(eos_cfg)
    eos_2 = int(cfg.get("bos_token_id", 151643))
    return eos_1, eos_2


def build_layout_and_tensor_map(
    cfg: dict,
    tok_len: int,
    max_seq_len: int,
    quant: str = "q4_0",
    lm_head_quant: str = "q8_0",
    emb_quant: str = "q8_0",
    ba_quant: str = "f32",
    kv_fp16: bool = True,
    pad_align: int = 0,
):
    dim = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", dim // n_heads))
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    tie_emb = bool(cfg.get("tie_word_embeddings", False))

    full_attn_interval = int(cfg.get("full_attention_interval", 4))
    if "rotary_dim" in cfg:
        rotary_dim = int(cfg["rotary_dim"])
    else:
        partial_rot = float(cfg.get("partial_rotary_factor", 1.0))
        rotary_dim = int(round(head_dim * partial_rot))
    assert rotary_dim > 0 and rotary_dim <= head_dim and rotary_dim % 2 == 0, (
        f"Invalid rotary_dim={rotary_dim} for head_dim={head_dim}"
    )

    lin_kh = int(cfg["linear_num_key_heads"])
    lin_vh = int(cfg["linear_num_value_heads"])
    lin_kd = int(cfg["linear_key_head_dim"])
    lin_vd = int(cfg["linear_value_head_dim"])
    conv_k = int(cfg["linear_conv_kernel_dim"])
    assert lin_vh % lin_kh == 0, f"linear_num_value_heads={lin_vh} must be divisible by key_heads={lin_kh}"

    n_experts = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    moe_hid = int(cfg["moe_intermediate_size"])
    shared_hid = int(cfg.get("shared_expert_intermediate_size", 0))
    norm_topk_prob = bool(cfg.get("norm_topk_prob", True))
    eos_1, eos_2 = _resolve_eos(cfg)
    layer_types = _resolve_layer_types(cfg, n_layers, full_attn_interval)

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    key_dim = lin_kh * lin_kd
    val_dim = lin_vh * lin_vd
    conv_dim = 2 * key_dim + val_dim
    qkvz_dim = 2 * key_dim + 2 * val_dim

    dim_stride = row_stride(dim, quant)
    qdim_stride = row_stride(q_dim, quant)
    val_stride = row_stride(val_dim, quant)
    hid_stride = row_stride(moe_hid, quant)
    shid_stride = row_stride(shared_hid, quant) if shared_hid > 0 else 0
    ba_stride = row_stride(dim, ba_quant)
    ba_quant_code = BA_QUANT_MAP[ba_quant]

    off_layer_offsets = HEADER_V4_SIZE
    off_layer_types = align64(off_layer_offsets + 8 * n_layers)
    off_tokenizer = align64(off_layer_types + n_layers)
    off_embed = align64(off_tokenizer + tok_len)
    embed_bytes = vocab_size * row_stride(dim, emb_quant)

    if tie_emb:
        off_lm_head = 0
        after_head = off_embed + embed_bytes
    else:
        off_lm_head = align64(off_embed + embed_bytes)
        after_head = off_lm_head + vocab_size * row_stride(dim, lm_head_quant)

    off_layers = align64(after_head)

    # Map every expected HuggingFace tensor name -> (file_offset, expected_shape, kind, transform, extra)
    tensor_map = {}
    tensor_map["model.embed_tokens.weight"] = (off_embed, (vocab_size, dim), emb_quant, None, None)
    if not tie_emb:
        tensor_map["lm_head.weight"] = (off_lm_head, (vocab_size, dim), lm_head_quant, None, None)

    layer_offsets = []
    cur_off = off_layers
    expert_down_off = align64(2 * moe_hid * dim_stride)
    expert_stride = align64(expert_down_off + dim * hid_stride)

    for l in range(n_layers):
        lbase = cur_off
        layer_offsets.append(lbase)
        p = f"model.layers.{l}"
        pos = 0

        if layer_types[l] == LAYER_TYPE_LINEAR_ATTN:
            tensor_map[f"{p}.input_layernorm.weight"] = (lbase + pos, (dim,), "f32", "norm_preadd", None)
            pos += dim * 4
            tensor_map[f"{p}.post_attention_layernorm.weight"] = (lbase + pos, (dim,), "f32", "norm_preadd", None)
            pos += dim * 4
            # Qwen3NextRMSNormGated uses w verbatim (no +1.0)
            tensor_map[f"{p}.linear_attn.norm.weight"] = (lbase + pos, (lin_vd,), "f32", None, None)
            pos += lin_vd * 4
            tensor_map[f"{p}.linear_attn.A_log"] = (lbase + pos, (lin_vh,), "f32", None, None)
            pos += lin_vh * 4
            tensor_map[f"{p}.linear_attn.dt_bias"] = (lbase + pos, (lin_vh,), "f32", None, None)
            pos += lin_vh * 4

            pos = align64(pos)
            tensor_map[f"{p}.linear_attn.conv1d.weight"] = (
                lbase + pos,
                (conv_dim, 1, conv_k),
                "f32",
                "conv1d",
                None,
            )
            pos += conv_k * conv_dim * 4

            pos = align64(pos)
            tensor_map[f"{p}.linear_attn.in_proj_ba.weight"] = (
                lbase + pos,
                (2 * lin_vh, dim),
                ba_quant,
                "reorder_ba",
                (lin_kh, lin_vh),
            )
            pos += (2 * lin_vh) * ba_stride

            pos = align64(pos)
            tensor_map[f"{p}.linear_attn.in_proj_qkvz.weight"] = (
                lbase + pos,
                (qkvz_dim, dim),
                quant,
                "reorder_qkvz",
                (lin_kh, lin_kd, lin_vh, lin_vd),
            )
            pos += qkvz_dim * dim_stride

            pos = align64(pos)
            tensor_map[f"{p}.linear_attn.out_proj.weight"] = (lbase + pos, (dim, val_dim), quant, None, None)
            pos += dim * val_stride
        else:
            tensor_map[f"{p}.input_layernorm.weight"] = (lbase + pos, (dim,), "f32", "norm_preadd", None)
            pos += dim * 4
            tensor_map[f"{p}.self_attn.q_norm.weight"] = (lbase + pos, (head_dim,), "f32", "norm_preadd", None)
            pos += head_dim * 4
            tensor_map[f"{p}.self_attn.k_norm.weight"] = (lbase + pos, (head_dim,), "f32", "norm_preadd", None)
            pos += head_dim * 4
            tensor_map[f"{p}.post_attention_layernorm.weight"] = (lbase + pos, (dim,), "f32", "norm_preadd", None)
            pos += dim * 4

            pos = align64(pos)
            tensor_map[f"{p}.self_attn.q_proj.weight"] = (
                lbase + pos,
                (2 * q_dim, dim),
                quant,
                "reorder_q_gate",
                (n_heads, head_dim),
            )
            pos += 2 * q_dim * dim_stride
            # Zero gap before k_proj and v_proj (fused [Q, Gate, K, V] matmul)
            tensor_map[f"{p}.self_attn.k_proj.weight"] = (lbase + pos, (kv_dim, dim), quant, None, None)
            pos += kv_dim * dim_stride
            tensor_map[f"{p}.self_attn.v_proj.weight"] = (lbase + pos, (kv_dim, dim), quant, None, None)
            pos += kv_dim * dim_stride

            pos = align64(pos)
            tensor_map[f"{p}.self_attn.o_proj.weight"] = (lbase + pos, (dim, q_dim), quant, None, None)
            pos += dim * qdim_stride

        # MoE Router
        pos = align64(pos)
        tensor_map[f"{p}.mlp.gate.weight"] = (lbase + pos, (n_experts, dim), "f32", None, None)
        pos += n_experts * dim * 4

        # Shared Expert + Scalar Gate
        if shared_hid > 0:
            pos = align64(pos)
            tensor_map[f"{p}.mlp.shared_expert_gate.weight"] = (lbase + pos, (1, dim), "f32", "squeeze_1d", None)
            pos += dim * 4

            pos = align64(pos)
            tensor_map[f"{p}.mlp.shared_expert.gate_proj.weight"] = (lbase + pos, (shared_hid, dim), quant, None, None)
            pos += shared_hid * dim_stride
            tensor_map[f"{p}.mlp.shared_expert.up_proj.weight"] = (lbase + pos, (shared_hid, dim), quant, None, None)
            pos += shared_hid * dim_stride

            pos = align64(pos)
            tensor_map[f"{p}.mlp.shared_expert.down_proj.weight"] = (lbase + pos, (dim, shared_hid), quant, None, None)
            pos += dim * shid_stride

        # Routed Experts
        pos = align64(pos)
        for e in range(n_experts):
            ebase = lbase + pos + e * expert_stride
            ep = f"{p}.mlp.experts.{e}"
            tensor_map[f"{ep}.gate_proj.weight"] = (ebase, (moe_hid, dim), quant, None, None)
            tensor_map[f"{ep}.up_proj.weight"] = (ebase + moe_hid * dim_stride, (moe_hid, dim), quant, None, None)
            tensor_map[f"{ep}.down_proj.weight"] = (ebase + expert_down_off, (dim, moe_hid), quant, None, None)
        pos += n_experts * expert_stride

        cur_off += align64(pos)

    off_final_norm = align64(cur_off)
    tensor_map["model.norm.weight"] = (off_final_norm, (dim,), "f32", "norm_preadd", None)

    model_end = align64(off_final_norm + dim * 4)
    if pad_align > 0:
        file_size = ((model_end + pad_align - 1) // pad_align) * pad_align
    else:
        file_size = model_end

    flags = (
        (FLAG_TIED_EMB if tie_emb else 0)
        | FLAG_QK_NORM
        | FLAG_FP16_SCALES
        | (FLAG_Q4_0 if quant == "q4_0" else 0)
        | (FLAG_NORM_TOPK_PROB if norm_topk_prob else 0)
        | (FLAG_MOE if n_experts > 0 else 0)
        | (FLAG_LM_HEAD_Q8 if lm_head_quant == "q8_0" else 0)
        | (FLAG_EMB_Q8 if emb_quant == "q8_0" else 0)
        | (FLAG_KV_FP16 if kv_fp16 else 0)
        | FLAG_HYBRID_DELTANET
        | (FLAG_SHARED_EXPERT if shared_hid > 0 else 0)
        | FLAG_ATTN_GATE
        | FLAG_RMSNORM_PREADDED
    )

    meta = {
        "dim": dim,
        "moe_hid": moe_hid,
        "shared_hid": shared_hid,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "full_attn_interval": full_attn_interval,
        "lin_kh": lin_kh,
        "lin_vh": lin_vh,
        "lin_kd": lin_kd,
        "lin_vd": lin_vd,
        "conv_k": conv_k,
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
        "eos_1": eos_1,
        "eos_2": eos_2,
        "tie_emb": tie_emb,
        "n_experts": n_experts,
        "top_k": top_k,
        "flags": flags,
        "off_layer_offsets": off_layer_offsets,
        "off_layer_types": off_layer_types,
        "layer_offsets": layer_offsets,
        "layer_types": layer_types,
        "ba_quant": ba_quant,
        "ba_quant_code": ba_quant_code,
        "off_tokenizer": off_tokenizer,
        "off_embed": off_embed,
        "off_lm_head": off_lm_head,
        "off_layers": off_layers,
        "off_final_norm": off_final_norm,
        "file_size": file_size,
        "model_end": model_end,
    }
    return meta, tensor_map


def _apply_transform(arr: np.ndarray, transform: str | None, extra) -> np.ndarray:
    if transform is None:
        return arr
    if transform == "norm_preadd":
        return (np.float32(1.0) + arr).astype(np.float32)
    if transform == "conv1d":
        return np.ascontiguousarray(arr[:, 0, :].T, dtype=np.float32)
    if transform == "reorder_ba":
        lin_kh, lin_vh = extra
        return reorder_ba_hf_to_v4(arr, lin_kh, lin_vh)
    if transform == "reorder_qkvz":
        lin_kh, lin_kd, lin_vh, lin_vd = extra
        return reorder_qkvz_hf_to_v4(arr, lin_kh, lin_kd, lin_vh, lin_vd)
    if transform == "reorder_q_gate":
        n_heads, head_dim = extra
        return reorder_q_gate_hf_to_v4(arr, n_heads, head_dim)
    if transform == "squeeze_1d":
        return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)
    raise ValueError(f"Unknown transform: {transform}")


def _quantize_and_write_chunk(
    raw: bytes,
    dtype: str,
    chunk_shape: tuple[int, ...],
    out_f,
    out_offset: int,
    kind: str,
    transform: str | None,
    extra,
    write_lock: threading.Lock,
    sem: threading.Semaphore,
):
    try:
        arr = decode_tensor_f32(raw, dtype, chunk_shape)
        arr = _apply_transform(arr, transform, extra)
        if kind == "f32":
            packed = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif kind == "q4_0":
            packed = quantize_matrix_q4_0_row_split(arr)
        elif kind == "q8_0":
            packed = quantize_matrix_q8_0_row_split(arr)
        else:
            raise ValueError(f"Unsupported quant kind: {kind}")
        with write_lock:
            out_f.seek(out_offset)
            out_f.write(packed)
    finally:
        sem.release()


def process_shard_file(
    shard_path: str,
    out_f,
    tensor_map: dict,
    written_tensors: set,
    workers: int = 8,
    chunk_rows: int = 4096,
):
    workers = max(1, workers)
    max_in_flight = max(workers * 2, 4)
    sem = threading.Semaphore(max_in_flight)
    write_lock = threading.Lock()
    futures = []
    shard_tensors = []
    ignored_mtp = 0

    with open(shard_path, "rb") as sf, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        hdr, data_offset = load_safetensors_header(sf)
        for name, tmeta in hdr.items():
            if name == "__metadata__":
                continue
            if name.startswith("mtp."):
                ignored_mtp += 1
                continue
            if name not in tensor_map:
                raise KeyError(f"Unexpected non-mtp tensor in {shard_path}: {name}")

            out_off, expected_shape, kind, transform, extra = tensor_map[name]
            shape = tuple(tmeta["shape"])
            # Tolerate pre-squeezed (dim,) for shared_expert_gate.weight if encountered
            if transform == "squeeze_1d" and shape == (expected_shape[-1],):
                pass
            else:
                assert shape == expected_shape, f"{name}: got shape {shape}, expected {expected_shape}"

            start, end = tmeta["data_offsets"]
            dtype = tmeta["dtype"]
            assert dtype in ("BF16", "F16", "F32"), f"{name}: unsupported dtype {dtype}"
            shard_tensors.append(name)

            # Row-chunked streaming only when no cross-row transform is needed
            if transform is None and kind != "f32" and len(shape) == 2 and shape[0] > chunk_rows:
                M, K = shape
                elem_bytes = 4 if dtype == "F32" else 2
                row_bytes = K * elem_bytes
                assert end - start == M * row_bytes, (
                    f"{name}: byte len {end - start} != expected {M * row_bytes}"
                )
                stride = row_stride(K, kind)
                for r0 in range(0, M, chunk_rows):
                    r1 = min(M, r0 + chunk_rows)
                    c_rows = r1 - r0
                    sem.acquire()
                    try:
                        sf.seek(data_offset + start + r0 * row_bytes)
                        raw = sf.read(c_rows * row_bytes)
                        fut = pool.submit(
                            _quantize_and_write_chunk,
                            raw,
                            dtype,
                            (c_rows, K),
                            out_f,
                            out_off + r0 * stride,
                            kind,
                            None,
                            None,
                            write_lock,
                            sem,
                        )
                    except BaseException:
                        sem.release()
                        raise
                    futures.append(fut)
            else:
                sem.acquire()
                try:
                    sf.seek(data_offset + start)
                    raw = sf.read(end - start)
                    fut = pool.submit(
                        _quantize_and_write_chunk,
                        raw,
                        dtype,
                        shape,
                        out_f,
                        out_off,
                        kind,
                        transform,
                        extra,
                        write_lock,
                        sem,
                    )
                except BaseException:
                    sem.release()
                    raise
                futures.append(fut)

            # Reap completed futures periodically to keep memory bounded and surface errors early
            if len(futures) >= max_in_flight:
                still_pending = []
                for fut in futures:
                    if fut.done():
                        fut.result()
                    else:
                        still_pending.append(fut)
                futures = still_pending

        for fut in futures:
            fut.result()

    written_tensors.update(shard_tensors)
    return len(shard_tensors), ignored_mtp


def _download_shard(repo: str, revision: str, shard_name: str, tmp_dir: str = None) -> str:
    with tempfile.NamedTemporaryFile(suffix=".safetensors", dir=tmp_dir, delete=False) as tf:
        tmp_path = tf.name
    try:
        hf_download_file(repo, revision, shard_name, tmp_path)
        return tmp_path
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def validate_index_against_tensor_map(idx_json: dict, tensor_map: dict) -> dict:
    weight_map = idx_json.get("weight_map", {})
    mtp_keys = {k for k in weight_map if k.startswith("mtp.")}
    active_keys = set(weight_map.keys()) - mtp_keys
    expected_keys = set(tensor_map.keys())
    missing = sorted(expected_keys - active_keys)
    unexpected = sorted(active_keys - expected_keys)
    return {
        "total_index_keys": len(weight_map),
        "ignored_mtp_keys": len(mtp_keys),
        "active_index_keys": len(active_keys),
        "mapped_keys": len(expected_keys),
        "shards": sorted(set(weight_map.values())),
        "missing": missing,
        "unexpected": unexpected,
    }


def export_qwen3_next(
    out_path: str = None,
    model_dir: str = None,
    hf_repo: str = None,
    revision: str = "main",
    max_seq_len: int = 4096,
    quant: str = "q4_0",
    lm_head_quant: str = "q8_0",
    emb_quant: str = "q8_0",
    ba_quant: str = "f32",
    kv_fp16: bool = True,
    pad_align: int = 0,
    tmp_dir: str = None,
    workers: int = 8,
    dry_run: bool = False,
):
    assert bool(model_dir) != bool(hf_repo), "Specify exactly one of --model-dir or --hf-repo"
    assert dry_run or bool(out_path), "Specify --out / --output (unless --dry-run is set)"
    t0 = time.time()

    if model_dir:
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tj_path = os.path.join(model_dir, "tokenizer.json")
        if os.path.exists(tj_path):
            with open(tj_path, "r", encoding="utf-8") as f:
                tj = json.load(f)
        elif dry_run:
            tj = None
        else:
            raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                idx_json = json.load(f)
            shards = sorted(set(idx_json["weight_map"].values()))
        else:
            idx_json = None
            shards = ["model.safetensors"]
    else:
        cfg = hf_download_json(hf_repo, revision, "config.json")
        tj = hf_download_json(hf_repo, revision, "tokenizer.json", required=not dry_run)
        idx_json = hf_download_json(hf_repo, revision, "model.safetensors.index.json", required=False)
        if idx_json is not None:
            shards = sorted(set(idx_json["weight_map"].values()))
        else:
            shards = ["model.safetensors"]

    if tmp_dir:
        os.makedirs(tmp_dir, exist_ok=True)

    vocab_size = int(cfg["vocab_size"])
    if tj is not None:
        tok_blob = build_tokenizer_blob(tj, vocab_size)
        tok_len = len(tok_blob)
    else:
        tok_blob = b""
        tok_len = 0

    meta, tensor_map = build_layout_and_tensor_map(
        cfg=cfg,
        tok_len=tok_len,
        max_seq_len=max_seq_len,
        quant=quant,
        lm_head_quant=lm_head_quant,
        emb_quant=emb_quant,
        ba_quant=ba_quant,
        kv_fp16=kv_fp16,
        pad_align=pad_align,
    )

    if idx_json is not None:
        check = validate_index_against_tensor_map(idx_json, tensor_map)
        print(
            f"Index check  : {check['active_index_keys']:,} active / {check['total_index_keys']:,} total "
            f"(ignored mtp.*={check['ignored_mtp_keys']:,}, shards={len(check['shards'])})",
            flush=True,
        )
        assert not check["missing"], f"Missing tensors in index ({len(check['missing'])}): {check['missing'][:10]}"
        assert not check["unexpected"], f"Unexpected non-mtp tensors ({len(check['unexpected'])}): {check['unexpected'][:10]}"

    n_lin = sum(1 for lt in meta["layer_types"] if lt == LAYER_TYPE_LINEAR_ATTN)
    n_full = sum(1 for lt in meta["layer_types"] if lt == LAYER_TYPE_FULL_ATTN)

    if dry_run:
        print(f"\nDry-run layout verification complete:", flush=True)
        print(f"  Format       : .asmbin v{VERSION_V4} (quant={quant}, ba_quant={ba_quant}, lm_head={lm_head_quant}, emb={emb_quant}, kv_fp16={kv_fp16}, flags=0x{meta['flags']:x})", flush=True)
        print(f"  Layers       : {meta['n_layers']} ({n_lin} DeltaNet + {n_full} Full Attn), rotary_dim={meta['rotary_dim']}/{meta['head_dim']}", flush=True)
        print(f"  MoE          : n_experts={meta['n_experts']}, top_k={meta['top_k']}, moe_hid={meta['moe_hid']}, shared_hid={meta['shared_hid']}", flush=True)
        print(f"  Mapped keys  : {len(tensor_map):,}", flush=True)
        print(f"  Model size   : {meta['file_size']:,} bytes ({meta['file_size'] / (1024**3):.4f} GiB) [tok_len={tok_len:,} B]", flush=True)
        return meta

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    written_tensors = set()
    total_ignored_mtp = 0

    with open(out_path, "wb") as out:
        # Pre-size output file cleanly (supports arbitrary out-of-order shard offsets)
        out.seek(meta["file_size"] - 1)
        out.write(b"\x00")
        out.seek(0)
        out.write(b"\x00" * HEADER_V4_SIZE)

        # Write layer offset & layer type tables + tokenizer section
        out.seek(meta["off_layer_offsets"])
        out.write(struct.pack(f"<{meta['n_layers']}Q", *meta["layer_offsets"]))
        out.seek(meta["off_layer_types"])
        out.write(struct.pack(f"<{meta['n_layers']}B", *meta["layer_types"]))
        out.seek(meta["off_tokenizer"])
        out.write(tok_blob)

        if model_dir:
            for i, shard_name in enumerate(shards):
                st_t = time.time()
                shard_path = os.path.join(model_dir, shard_name)
                print(f"[{i+1}/{len(shards)}] Processing {shard_name}...", flush=True)
                n_proc, n_mtp = process_shard_file(
                    shard_path, out, tensor_map, written_tensors, workers=workers
                )
                total_ignored_mtp += n_mtp
                print(
                    f"  done {n_proc} tensors in {time.time() - st_t:.1f}s "
                    f"({len(written_tensors)}/{len(tensor_map)} mapped, mtp ignored={total_ignored_mtp})",
                    flush=True,
                )
        elif shards:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                next_future = prefetch_pool.submit(_download_shard, hf_repo, revision, shards[0], tmp_dir)
                try:
                    for i, shard_name in enumerate(shards):
                        st_t = time.time()
                        print(f"[{i+1}/{len(shards)}] Streaming {hf_repo}/{shard_name}...", flush=True)
                        tmp_path = next_future.result()
                        next_future = None
                        if i + 1 < len(shards):
                            next_future = prefetch_pool.submit(
                                _download_shard, hf_repo, revision, shards[i + 1], tmp_dir
                            )
                        try:
                            n_proc, n_mtp = process_shard_file(
                                tmp_path, out, tensor_map, written_tensors, workers=workers
                            )
                            total_ignored_mtp += n_mtp
                        finally:
                            if tmp_path and os.path.exists(tmp_path):
                                os.unlink(tmp_path)
                        print(
                            f"  done {n_proc} tensors in {time.time() - st_t:.1f}s "
                            f"({len(written_tensors)}/{len(tensor_map)} mapped, mtp ignored={total_ignored_mtp})",
                            flush=True,
                        )
                finally:
                    if next_future is not None:
                        if not next_future.cancel():
                            try:
                                leftover = next_future.result()
                                if leftover and os.path.exists(leftover):
                                    os.unlink(leftover)
                            except Exception:
                                pass

        missing = set(tensor_map.keys()) - written_tensors
        assert not missing, f"Missing expected tensors ({len(missing)}): {sorted(missing)[:10]}"

        header = struct.pack(
            HEADER_V4_FMT,
            MAGIC,
            VERSION_V4,
            meta["dim"],
            meta["moe_hid"],
            meta["n_layers"],
            meta["n_heads"],
            meta["n_kv_heads"],
            meta["head_dim"],
            meta["vocab_size"],
            meta["max_seq_len"],
            meta["rms_norm_eps"],
            meta["rope_theta"],
            meta["eos_1"],
            meta["eos_2"],
            HT_MASK,
            meta["flags"],
            meta["off_tokenizer"],
            meta["off_embed"],
            meta["off_layers"],
            0,  # layer_stride unused in v4
            meta["off_final_norm"],
            meta["file_size"],
            meta["off_lm_head"],
            meta["n_experts"],
            meta["top_k"],
            meta["full_attn_interval"],
            meta["rotary_dim"],
            meta["lin_kh"],
            meta["lin_vh"],
            meta["lin_kd"],
            meta["lin_vd"],
            meta["conv_k"],
            meta["shared_hid"],
            meta["off_layer_offsets"],
            meta["off_layer_types"],
            meta["ba_quant_code"],
            b"\x00" * 76,
        )
        assert len(header) == HEADER_V4_SIZE
        out.seek(0)
        out.write(header)

    dt = time.time() - t0
    print(f"\nExport complete: {out_path}", flush=True)
    print(
        f"  Format       : .asmbin v{VERSION_V4} (quant={quant}, ba_quant={ba_quant}, lm_head={lm_head_quant}, "
        f"emb={emb_quant}, kv_fp16={kv_fp16}, flags=0x{meta['flags']:x})",
        flush=True,
    )
    print(
        f"  Layers       : {meta['n_layers']} ({n_lin} DeltaNet + {n_full} Full Attn), rotary_dim={meta['rotary_dim']}/{meta['head_dim']}",
        flush=True,
    )
    print(
        f"  MoE          : n_experts={meta['n_experts']}, top_k={meta['top_k']}, "
        f"moe_hid={meta['moe_hid']}, shared_hid={meta['shared_hid']}",
        flush=True,
    )
    print(f"  Ignored mtp.*: {total_ignored_mtp:,}", flush=True)
    print(
        f"  Total size   : {meta['file_size']:,} bytes ({meta['file_size'] / (1024**2):.2f} MiB, "
        f"{meta['file_size'] / (1024**3):.4f} GiB)",
        flush=True,
    )
    print(f"  Elapsed      : {dt:.2f} s", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description="Export Qwen3-Next safetensors to .asmbin v4")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model-dir", help="Local directory containing config.json, tokenizer.json, safetensors")
    src.add_argument("--hf-repo", help="HuggingFace repo ID (e.g. Qwen/Qwen3-Next-80B-A3B-Instruct)")
    ap.add_argument("--revision", default="main", help="HuggingFace branch/tag/commit")
    ap.add_argument("--out", "--output", dest="output", required=False, help="Output .asmbin path")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--quant", choices=["q4_0", "q8_0"], default="q4_0")
    ap.add_argument("--lm-head-quant", choices=["q8_0", "q4_0"], default="q8_0")
    ap.add_argument("--emb-quant", choices=["q8_0", "q4_0"], default="q8_0")
    ap.add_argument("--ba-quant", choices=["f32", "q8_0", "q4_0"], default="f32")
    ap.add_argument("--kv-fp16", dest="kv_fp16", action="store_true", default=True, help="Use FP16 KV-cache (default: True)")
    ap.add_argument("--no-kv-fp16", dest="kv_fp16", action="store_false", help="Use FP32 KV-cache")
    ap.add_argument("--pad-align", type=int, default=0, help="Pad output file size to multiple of N bytes (0 = 64B)")
    ap.add_argument("--tmp-dir", default=None, help="Temporary directory for streamed HuggingFace shards")
    ap.add_argument("--workers", type=int, default=8, help="Worker threads for parallel quantization (default: 8)")
    ap.add_argument("--dry-run", action="store_true", help="Validate config + safetensors index layout without downloading shards")
    args = ap.parse_args()

    export_qwen3_next(
        out_path=args.output,
        model_dir=args.model_dir,
        hf_repo=args.hf_repo,
        revision=args.revision,
        max_seq_len=args.max_seq_len,
        quant=args.quant,
        lm_head_quant=args.lm_head_quant,
        emb_quant=args.emb_quant,
        ba_quant=args.ba_quant,
        kv_fp16=args.kv_fp16,
        pad_align=args.pad_align,
        tmp_dir=args.tmp_dir,
        workers=args.workers,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
