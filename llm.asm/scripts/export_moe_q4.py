#!/usr/bin/env python3
"""
Streaming HuggingFace / local safetensors exporter for .asmbin v3:
  - Supports dense and MoE Qwen3 models (e.g. Qwen/Qwen3-30B-A3B)
  - Supports Q4_0 and Q8_0 (FP16 scales), untied lm_head, FP16 KV-cache flag
  - Pure Python + NumPy (NO PyTorch / transformers required!)
  - Streams HuggingFace shards one-by-one with bounded RAM & disk usage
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
VERSION_V3 = 3

FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
FLAG_Q4_0 = 8
FLAG_NORM_TOPK_PROB = 16
FLAG_MOE = 32
FLAG_LM_HEAD_Q8 = 64
FLAG_EMB_Q8 = 128
FLAG_KV_FP16 = 256

HEADER_SIZE = 128
TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15


def align64(n: int) -> int:
    return (n + 63) & ~63


def row_stride(cols: int, quant: str) -> int:
    assert cols % 32 == 0, f"K={cols} must be a multiple of 32"
    if quant == "q4_0":
        return (cols >> 1) + (cols >> 4)
    elif quant == "q8_0":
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
    elif dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    elif dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    else:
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


def quantize_chunked_write(out_f, out_offset: int, w: np.ndarray, quant: str, chunk_rows: int = 4096):
    out_f.seek(out_offset)
    if quant == "f32":
        out_f.write(w.astype("<f4", copy=False).tobytes())
        return
    qfn = quantize_matrix_q4_0_row_split if quant == "q4_0" else quantize_matrix_q8_0_row_split
    M = w.shape[0]
    for r0 in range(0, M, chunk_rows):
        out_f.write(qfn(w[r0 : r0 + chunk_rows]))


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
        f"tok_bytes={len(tok_bytes):,} B"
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


def _curl_head_size(curl_bin: str, url: str, headers: dict, timeout: int = 30):
    """Best-effort expected size of the final object (None when unknown)."""
    cmd = [curl_bin, "-sSIL", "--connect-timeout", str(timeout), "--max-time", "120"]
    for hk, hv in headers.items():
        cmd.extend(["-H", f"{hk}: {hv}"])
    cmd.append(url)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    linked = None
    last_len = None
    for line in (proc.stdout or "").splitlines():
        k, _, v = line.partition(":")
        k = k.strip().lower()
        v = v.strip()
        if k == "x-linked-size" and v.isdigit():
            linked = int(v)
        elif k == "content-length" and v.isdigit():
            last_len = int(v)
    return linked if linked is not None else last_len


def validate_safetensors_file(path: str, expected_size=None) -> None:
    """Raise ValueError if the file is not a complete safetensors file."""
    size = os.path.getsize(path)
    if expected_size is not None and size != expected_size:
        raise ValueError(f"size {size} != expected {expected_size}")
    if size < 8:
        raise ValueError(f"file too small ({size} bytes)")
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        if hlen <= 0 or 8 + hlen > size:
            raise ValueError(f"bad safetensors header length {hlen} for file size {size}")
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    end = 0
    for k, v in hdr.items():
        if k != "__metadata__":
            end = max(end, int(v["data_offsets"][1]))
    if 8 + hlen + end > size:
        raise ValueError(f"truncated: header expects {8 + hlen + end} bytes, file has {size}")


def _rm(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _load_json_file(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _download_with_retry(
    url: str,
    dst_path: str,
    headers: dict,
    required: bool = True,
    max_retries: int = 3,
    backoff_base: float = 2.0,
    backoff_cap: float = 300.0,
    connect_timeout: int = 30,
    speed_time: int = 60,
    speed_limit: int = 1024,
    resume: bool = False,
    validate=None,
    check_size: bool = False,
) -> bool:
    """Download URL to dst_path using curl (urllib fallback) with retries and exponential backoff.

    Returns True on success, False if required=False and the server returned HTTP 404.
    resume: keep dst_path.part between attempts and continue it with `curl -C -`.
    check_size: HEAD the URL for the expected size; a mismatch is retried.
    validate(path): called on the finished .part; raising means the file is bad (deleted, retried).
    The .part file is always removed on final failure.
    """
    curl_bin = shutil.which("curl")
    part_path = f"{dst_path}.part"
    last_err = None
    expected = None

    try:
        for attempt in range(max_retries + 1):
            try:
                if check_size and expected is None and curl_bin:
                    expected = _curl_head_size(curl_bin, url, headers, connect_timeout)
                have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
                if have and (not resume or not curl_bin or (expected is not None and have > expected)):
                    _rm(part_path)
                    have = 0
                if curl_bin:
                    if not (expected is not None and have == expected):
                        cmd = [
                            curl_bin, "-sSL",
                            "--connect-timeout", str(connect_timeout),
                            "--speed-time", str(speed_time),
                            "--speed-limit", str(speed_limit),
                            "-o", part_path,
                            "-w", "%{http_code}",
                        ]
                        if resume and have:
                            cmd.extend(["-C", "-"])
                        for hk, hv in headers.items():
                            cmd.extend(["-H", f"{hk}: {hv}"])
                        cmd.append(url)
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                        code_str = (proc.stdout or "").strip()
                        status = int(code_str) if code_str.isdigit() else 0
                        if proc.returncode != 0:
                            if proc.returncode == 33:  # server cannot resume
                                _rm(part_path)
                            raise RuntimeError(f"curl exit {proc.returncode}: {(proc.stderr or '').strip()}")
                        if status == 404:
                            _rm(part_path)
                            if not required:
                                return False
                            raise FileNotFoundError(f"HTTP 404 for {url}")
                        if status < 200 or status >= 300:
                            _rm(part_path)  # an error body may have been written / appended
                            raise RuntimeError(f"HTTP {status} for {url}")
                else:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=max(connect_timeout, speed_time)) as resp:
                        with open(part_path, "wb") as f:
                            while True:
                                chunk = resp.read(8 * 1024 * 1024)
                                if not chunk:
                                    break
                                f.write(chunk)
                got = os.path.getsize(part_path)
                if expected is not None and got != expected:
                    if got > expected:
                        _rm(part_path)
                    raise RuntimeError(f"size mismatch for {os.path.basename(url)}: got {got}, expected {expected}")
                if validate is not None:
                    try:
                        validate(part_path)
                    except Exception:
                        _rm(part_path)
                        raise
                os.replace(part_path, dst_path)
                return True
            except FileNotFoundError:
                raise
            except urllib.error.HTTPError as exc:
                _rm(part_path)
                if exc.code == 404:
                    if not required:
                        return False
                    raise FileNotFoundError(f"HTTP 404 for {url}") from exc
                last_err = exc
            except Exception as exc:
                if not resume:
                    _rm(part_path)
                last_err = exc

            if attempt < max_retries:
                wait_s = min(backoff_cap, backoff_base * (2**attempt))
                print(
                    f"  [retry {attempt + 1}/{max_retries}] download failed for {os.path.basename(url)} "
                    f"({last_err}); sleeping {wait_s:.1f}s...",
                    flush=True,
                )
                time.sleep(wait_s)

        raise RuntimeError(f"Failed to download {url} after {max_retries + 1} attempts: {last_err}")
    except BaseException:
        _rm(part_path)
        raise


def hf_download_json(
    repo: str,
    revision: str,
    filename: str,
    required: bool = True,
    max_retries: int = 5,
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
            validate=_load_json_file,
        )
        if not ok:
            return None
        return _load_json_file(tmp_path)
    finally:
        _rm(tmp_path)


def hf_download_file(
    repo: str,
    revision: str,
    filename: str,
    dst_path: str,
    max_retries: int = 7,
    backoff_base: float = 5.0,
):
    """Shard download: 8 attempts, backoff 5,10,...,300 s cap, resume, size + safetensors check."""
    url = hf_url(repo, revision, filename)
    _download_with_retry(
        url,
        dst_path,
        hf_headers(),
        required=True,
        max_retries=max_retries,
        backoff_base=backoff_base,
        resume=True,
        check_size=True,
        validate=validate_safetensors_file,
    )


def build_layout_and_tensor_map(
    cfg: dict,
    tok_len: int,
    max_seq_len: int,
    quant: str,
    lm_head_quant: str,
    emb_quant: str,
    kv_fp16: bool,
    pad_align: int,
):
    dim = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", dim // n_heads))
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    tie_emb = bool(cfg.get("tie_word_embeddings", True))

    n_experts = int(cfg.get("num_experts", 0))
    top_k = int(cfg.get("num_experts_per_tok", 0))
    is_moe = n_experts > 0
    if is_moe:
        assert top_k > 0, "MoE config has num_experts > 0 but num_experts_per_tok == 0"
        hidden_dim = int(cfg["moe_intermediate_size"])
        norm_topk_prob = bool(cfg.get("norm_topk_prob", False))
    else:
        hidden_dim = int(cfg["intermediate_size"])
        norm_topk_prob = False

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    off_tokenizer = align64(HEADER_SIZE)
    off_embed = align64(off_tokenizer + tok_len)
    embed_bytes = vocab_size * row_stride(dim, emb_quant)

    if tie_emb:
        off_lm_head = 0
        after_head = off_embed + embed_bytes
    else:
        off_lm_head = align64(off_embed + embed_bytes)
        after_head = off_lm_head + vocab_size * row_stride(dim, lm_head_quant)

    off_layers = align64(after_head)

    # Per-layer deterministic layout matching shared/transformer.asm v3
    pos = 0
    off_in_norm = pos
    pos += dim * 4
    off_q_norm = pos
    pos += head_dim * 4
    off_k_norm = pos
    pos += head_dim * 4
    off_post_norm = pos
    pos += dim * 4

    dim_stride = row_stride(dim, quant)
    qdim_stride = row_stride(q_dim, quant)
    hid_stride = row_stride(hidden_dim, quant)

    pos = align64(pos)
    off_q_proj = pos
    pos += q_dim * dim_stride
    off_k_proj = pos  # zero padding between q/k/v for fused QKV matmul
    pos += kv_dim * dim_stride
    off_v_proj = pos
    pos += kv_dim * dim_stride

    pos = align64(pos)
    off_o_proj = pos
    pos += dim * qdim_stride

    if is_moe:
        pos = align64(pos)
        off_router = pos
        pos += n_experts * dim * 4
        pos = align64(pos)
        off_experts = pos
        expert_down_off = align64(2 * hidden_dim * dim_stride)
        expert_stride = align64(expert_down_off + dim * hid_stride)
        pos += n_experts * expert_stride
        layer_stride = align64(pos)
    else:
        pos = align64(pos)
        off_gate = pos
        pos += hidden_dim * dim_stride
        off_up = pos  # zero padding between gate/up for fused MLP matmul
        pos += hidden_dim * dim_stride
        pos = align64(pos)
        off_down = pos
        pos += dim * hid_stride
        layer_stride = align64(pos)
        off_router = 0
        off_experts = 0
        expert_down_off = 0
        expert_stride = 0

    off_final_norm = align64(off_layers + n_layers * layer_stride)
    model_end = align64(off_final_norm + dim * 4)
    if pad_align > 0:
        file_size = ((model_end + pad_align - 1) // pad_align) * pad_align
    else:
        file_size = model_end

    # Map every expected HuggingFace tensor name -> (file_offset, expected_shape, kind)
    tensor_map = {}
    tensor_map["model.embed_tokens.weight"] = (off_embed, (vocab_size, dim), emb_quant)
    if not tie_emb:
        tensor_map["lm_head.weight"] = (off_lm_head, (vocab_size, dim), lm_head_quant)
    tensor_map["model.norm.weight"] = (off_final_norm, (dim,), "f32")

    for l in range(n_layers):
        lbase = off_layers + l * layer_stride
        p = f"model.layers.{l}"
        tensor_map[f"{p}.input_layernorm.weight"] = (lbase + off_in_norm, (dim,), "f32")
        tensor_map[f"{p}.self_attn.q_norm.weight"] = (lbase + off_q_norm, (head_dim,), "f32")
        tensor_map[f"{p}.self_attn.k_norm.weight"] = (lbase + off_k_norm, (head_dim,), "f32")
        tensor_map[f"{p}.post_attention_layernorm.weight"] = (lbase + off_post_norm, (dim,), "f32")
        tensor_map[f"{p}.self_attn.q_proj.weight"] = (lbase + off_q_proj, (q_dim, dim), quant)
        tensor_map[f"{p}.self_attn.k_proj.weight"] = (lbase + off_k_proj, (kv_dim, dim), quant)
        tensor_map[f"{p}.self_attn.v_proj.weight"] = (lbase + off_v_proj, (kv_dim, dim), quant)
        tensor_map[f"{p}.self_attn.o_proj.weight"] = (lbase + off_o_proj, (dim, q_dim), quant)

        if is_moe:
            tensor_map[f"{p}.mlp.gate.weight"] = (lbase + off_router, (n_experts, dim), "f32")
            for e in range(n_experts):
                ebase = lbase + off_experts + e * expert_stride
                ep = f"{p}.mlp.experts.{e}"
                tensor_map[f"{ep}.gate_proj.weight"] = (ebase, (hidden_dim, dim), quant)
                tensor_map[f"{ep}.up_proj.weight"] = (ebase + hidden_dim * dim_stride, (hidden_dim, dim), quant)
                tensor_map[f"{ep}.down_proj.weight"] = (ebase + expert_down_off, (dim, hidden_dim), quant)
        else:
            tensor_map[f"{p}.mlp.gate_proj.weight"] = (lbase + off_gate, (hidden_dim, dim), quant)
            tensor_map[f"{p}.mlp.up_proj.weight"] = (lbase + off_up, (hidden_dim, dim), quant)
            tensor_map[f"{p}.mlp.down_proj.weight"] = (lbase + off_down, (dim, hidden_dim), quant)

    flags = (
        (FLAG_TIED_EMB if tie_emb else 0)
        | FLAG_QK_NORM
        | FLAG_FP16_SCALES
        | (FLAG_Q4_0 if quant == "q4_0" else 0)
        | (FLAG_NORM_TOPK_PROB if (is_moe and norm_topk_prob) else 0)
        | (FLAG_MOE if is_moe else 0)
        | (FLAG_LM_HEAD_Q8 if lm_head_quant == "q8_0" else 0)
        | (FLAG_EMB_Q8 if emb_quant == "q8_0" else 0)
        | (FLAG_KV_FP16 if kv_fp16 else 0)
    )

    meta = {
        "dim": dim,
        "hidden_dim": hidden_dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
        "tie_emb": tie_emb,
        "n_experts": n_experts,
        "top_k": top_k,
        "flags": flags,
        "off_tokenizer": off_tokenizer,
        "off_embed": off_embed,
        "off_lm_head": off_lm_head,
        "off_layers": off_layers,
        "layer_stride": layer_stride,
        "off_final_norm": off_final_norm,
        "file_size": file_size,
        "model_end": model_end,
    }
    return meta, tensor_map


def _quantize_and_write_chunk(
    raw: bytes,
    dtype: str,
    chunk_shape: tuple[int, ...],
    out_f,
    out_offset: int,
    kind: str,
    write_lock: threading.Lock,
    sem: threading.Semaphore,
):
    try:
        arr = decode_tensor_f32(raw, dtype, chunk_shape)
        if kind == "f32":
            packed = arr.astype("<f4", copy=False).tobytes()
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

    with open(shard_path, "rb") as sf, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        hdr, data_offset = load_safetensors_header(sf)
        for name, tmeta in hdr.items():
            if name == "__metadata__" or name not in tensor_map:
                continue
            out_off, expected_shape, kind = tensor_map[name]
            shape = tuple(tmeta["shape"])
            assert shape == expected_shape, f"{name}: got shape {shape}, expected {expected_shape}"
            start, end = tmeta["data_offsets"]
            dtype = tmeta["dtype"]
            shard_tensors.append(name)

            if kind == "f32" or len(shape) != 2:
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
                        write_lock,
                        sem,
                    )
                except BaseException:
                    sem.release()
                    raise
                futures.append(fut)
            else:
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


def export_moe(
    out_path: str,
    model_dir: str = None,
    hf_repo: str = None,
    revision: str = "main",
    max_seq_len: int = 4096,
    quant: str = "q4_0",
    lm_head_quant: str = "q8_0",
    emb_quant: str = "q8_0",
    kv_fp16: bool = True,
    pad_align: int = 0,
    tmp_dir: str = None,
    workers: int = 8,
):
    assert bool(model_dir) != bool(hf_repo), "Specify exactly one of --model-dir or --hf-repo"
    t0 = time.time()

    if model_dir:
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        with open(os.path.join(model_dir, "tokenizer.json"), "r", encoding="utf-8") as f:
            tj = json.load(f)
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                idx_json = json.load(f)
            shards = sorted(set(idx_json["weight_map"].values()))
        else:
            shards = ["model.safetensors"]
    else:
        cfg = hf_download_json(hf_repo, revision, "config.json")
        tj = hf_download_json(hf_repo, revision, "tokenizer.json")
        idx_json = hf_download_json(hf_repo, revision, "model.safetensors.index.json", required=False)
        if idx_json is not None:
            shards = sorted(set(idx_json["weight_map"].values()))
        else:
            shards = ["model.safetensors"]

    if tmp_dir:
        os.makedirs(tmp_dir, exist_ok=True)
        # leftovers of a crashed earlier run (random names, never reused) would eat the tight disk
        for name in os.listdir(tmp_dir):
            if name.startswith("tmp") and (name.endswith(".safetensors") or name.endswith(".safetensors.part")):
                _rm(os.path.join(tmp_dir, name))

    vocab_size = int(cfg["vocab_size"])
    tok_blob = build_tokenizer_blob(tj, vocab_size)
    meta, tensor_map = build_layout_and_tensor_map(
        cfg=cfg,
        tok_len=len(tok_blob),
        max_seq_len=max_seq_len,
        quant=quant,
        lm_head_quant=lm_head_quant,
        emb_quant=emb_quant,
        kv_fp16=kv_fp16,
        pad_align=pad_align,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    written_tensors = set()

    with open(out_path, "wb") as out:
        # Pre-size output file cleanly (supports arbitrary out-of-order shard offsets)
        out.seek(meta["file_size"] - 1)
        out.write(b"\x00")
        out.seek(0)
        out.write(b"\x00" * HEADER_SIZE)
        out.seek(meta["off_tokenizer"])
        out.write(tok_blob)

        if model_dir:
            for i, shard_name in enumerate(shards):
                st_t = time.time()
                shard_path = os.path.join(model_dir, shard_name)
                print(f"[{i+1}/{len(shards)}] Processing {shard_name}...")
                process_shard_file(shard_path, out, tensor_map, written_tensors, workers=workers)
                print(f"  done in {time.time() - st_t:.1f}s ({len(written_tensors)}/{len(tensor_map)} tensors)")
        elif shards:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                next_future = prefetch_pool.submit(_download_shard, hf_repo, revision, shards[0], tmp_dir)
                try:
                    for i, shard_name in enumerate(shards):
                        st_t = time.time()
                        print(f"[{i+1}/{len(shards)}] Streaming {hf_repo}/{shard_name}...")
                        tmp_path = next_future.result()
                        next_future = None
                        if i + 1 < len(shards):
                            next_future = prefetch_pool.submit(
                                _download_shard, hf_repo, revision, shards[i + 1], tmp_dir
                            )
                        try:
                            process_shard_file(
                                tmp_path, out, tensor_map, written_tensors, workers=workers
                            )
                        finally:
                            if tmp_path and os.path.exists(tmp_path):
                                os.unlink(tmp_path)
                        print(f"  done in {time.time() - st_t:.1f}s ({len(written_tensors)}/{len(tensor_map)} tensors)")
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

        eos_1 = 151645  # <|im_end|>
        eos_2 = 151643  # <|endoftext|>
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQQII",
            MAGIC,
            VERSION_V3,
            meta["dim"],
            meta["hidden_dim"],
            meta["n_layers"],
            meta["n_heads"],
            meta["n_kv_heads"],
            meta["head_dim"],
            meta["vocab_size"],
            meta["max_seq_len"],
            meta["rms_norm_eps"],
            meta["rope_theta"],
            eos_1,
            eos_2,
            HT_MASK,
            meta["flags"],
            meta["off_tokenizer"],
            meta["off_embed"],
            meta["off_layers"],
            meta["layer_stride"],
            meta["off_final_norm"],
            meta["file_size"],
            meta["off_lm_head"],
            meta["n_experts"],
            meta["top_k"],
        )
        assert len(header) == HEADER_SIZE
        out.seek(0)
        out.write(header)

    dt = time.time() - t0
    print(f"\nExport complete: {out_path}")
    print(f"  Format       : .asmbin v{VERSION_V3} (quant={quant}, lm_head={lm_head_quant}, emb={emb_quant}, kv_fp16={kv_fp16}, flags=0x{meta['flags']:x})")
    print(f"  MoE          : n_experts={meta['n_experts']}, top_k={meta['top_k']}, hidden_dim={meta['hidden_dim']}")
    print(f"  Total size   : {meta['file_size']:,} bytes ({meta['file_size'] / (1024**2):.2f} MiB)")
    print(f"  Elapsed      : {dt:.2f} s")


def main():
    ap = argparse.ArgumentParser(description="Export dense/MoE Qwen3 safetensors to .asmbin v3")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model-dir", help="Local directory containing config.json, tokenizer.json, safetensors")
    src.add_argument("--hf-repo", help="HuggingFace repo ID (e.g. Qwen/Qwen3-30B-A3B)")
    ap.add_argument("--revision", default="main", help="HuggingFace branch/tag/commit")
    ap.add_argument("--output", "--out", dest="output", required=True, help="Output .asmbin path")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--quant", choices=["q4_0", "q8_0"], default="q4_0")
    ap.add_argument("--lm-head-quant", choices=["q8_0", "q4_0"], default="q8_0")
    ap.add_argument("--emb-quant", choices=["q8_0", "q4_0"], default="q8_0")
    ap.add_argument("--kv-fp16", dest="kv_fp16", action="store_true", default=True, help="Use FP16 KV-cache (default: True)")
    ap.add_argument("--no-kv-fp16", dest="kv_fp16", action="store_false", help="Use FP32 KV-cache")
    ap.add_argument("--pad-align", type=int, default=0, help="Pad output file size to multiple of N bytes (0 = 64B)")
    ap.add_argument("--tmp-dir", default=None, help="Temporary directory for streamed HuggingFace shards")
    ap.add_argument("--workers", type=int, default=8, help="Worker threads for parallel quantization (default: 8)")
    args = ap.parse_args()

    export_moe(
        out_path=args.output,
        model_dir=args.model_dir,
        hf_repo=args.hf_repo,
        revision=args.revision,
        max_seq_len=args.max_seq_len,
        quant=args.quant,
        lm_head_quant=args.lm_head_quant,
        emb_quant=args.emb_quant,
        kv_fp16=args.kv_fp16,
        pad_align=args.pad_align,
        tmp_dir=args.tmp_dir,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
