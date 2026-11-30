#!/usr/bin/env python3
"""
Work Package 5 end-to-end synthetic parity verifier for .asmbin v4 (Qwen3-Next):
  - 4-layer hybrid model: 3 Gated DeltaNet + 1 Gated Full Attention
  - Partial RoPE (partial_rotary_factor=0.25 -> rotary_dim=16 on head_dim=64)
  - Qwen3NextRMSNorm (1 + w pre-added) vs Qwen3NextRMSNormGated (verbatim w)
  - Gated Full Attention (q_proj -> [Q, Gate], sigmoid output gate, FP16 KV-cache)
  - Shared Expert MoE (top-k routed experts + sigmoid-gated shared expert)
  - Q4_0 weights, Q8_0 embed/lm_head, FP32 routers/norms/conv1d/in_proj_ba

Verifies:
  1. Unquantized BF16->FP32 reference vs quantized .asmbin v4 reference.
  2. Compiled build/asm-llm (when present):
     - Single-turn logits cosine similarity > 0.999 vs quantized ref & 100% greedy match
     - 1T vs 12T bit-exactness (max_abs_diff == 0.0)
     - Multi-turn (--chat --raw) state continuity across turns + /clear state reset parity
"""

import argparse
import math
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

ASMBIN_MAGIC = b"ASML"
ASMBIN_VERSION_V4 = 4
HEADER_V4_SIZE = 256
HEADER_V4_FMT = "<4sIIIIIIIIIffIIIIQQQQQQQIIIIIIIIIIQQI76s"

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

HT_BITS = 19
HT_SIZE = 1 << HT_BITS
HT_MASK = HT_SIZE - 1
TOK_HEADER_SIZE = 64


def align64(n: int) -> int:
    return (n + 63) & ~63


def row_stride(cols: int, quant: str) -> int:
    if quant == "f32":
        return cols * 4
    if quant == "q8_0":
        return cols + (cols >> 4)
    if quant == "q4_0":
        return (cols >> 1) + (cols >> 4)
    raise ValueError(f"Unknown quant: {quant}")


def quantize_q8_0_matrix(mat: np.ndarray) -> bytes:
    rows, cols = mat.shape
    assert cols % 32 == 0
    nb = cols // 32
    blocks = mat.astype(np.float32).reshape(rows, nb, 32)
    amax = np.max(np.abs(blocks), axis=2)
    scales_f16 = (amax / np.float32(127.0)).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_s = np.where(scales_f32 > 0.0, np.float32(1.0) / scales_f32, np.float32(0.0))
    q = np.clip(np.rint(blocks * inv_s[:, :, None]), -127, 127).astype(np.int8)
    raw = np.concatenate(
        [q.reshape(rows, cols).view(np.uint8), scales_f16.astype("<f2").view(np.uint8).reshape(rows, nb * 2)],
        axis=1,
    )
    return raw.tobytes()


def quantize_q4_0_matrix(mat: np.ndarray) -> bytes:
    rows, cols = mat.shape
    assert cols % 32 == 0
    nb = cols // 32
    blocks = mat.astype(np.float32).reshape(rows, nb, 32)
    amax = np.max(np.abs(blocks), axis=2)
    scales_f16 = (amax / np.float32(7.0)).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_s = np.where(scales_f32 > 0.0, np.float32(1.0) / scales_f32, np.float32(0.0))
    q = np.clip(np.rint(blocks * inv_s[:, :, None]), -8, 7).astype(np.int32)
    u = (q + 8).astype(np.uint8)
    packed = (u[:, :, :16] | (u[:, :, 16:] << 4)).reshape(rows, cols // 2)
    raw = np.concatenate(
        [packed, scales_f16.astype("<f2").view(np.uint8).reshape(rows, nb * 2)],
        axis=1,
    )
    return raw.tobytes()


def dequant_q8_0_matrix(buf: memoryview, offset: int, rows: int, cols: int) -> np.ndarray:
    nb = cols // 32
    stride = cols + nb * 2
    raw = np.frombuffer(buf, dtype=np.uint8, count=rows * stride, offset=offset).reshape(rows, stride)
    q = raw[:, :cols].view(np.int8).reshape(rows, nb, 32).astype(np.float32)
    s = np.ascontiguousarray(raw[:, cols:]).view("<f2").reshape(rows, nb, 1).astype(np.float32)
    return (q * s).reshape(rows, cols)


def dequant_q4_0_matrix(buf: memoryview, offset: int, rows: int, cols: int) -> np.ndarray:
    nb = cols // 32
    k_half = cols // 2
    stride = k_half + nb * 2
    raw = np.frombuffer(buf, dtype=np.uint8, count=rows * stride, offset=offset).reshape(rows, stride)
    packed = raw[:, :k_half].reshape(rows, nb, 16)
    lo = (packed & 0x0F).astype(np.int16) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int16) - 8
    q = np.concatenate([lo, hi], axis=2).astype(np.float32)
    s = np.ascontiguousarray(raw[:, k_half:]).view("<f2").reshape(rows, nb, 1).astype(np.float32)
    return (q * s).reshape(rows, cols)


def f32_to_bf16_roundtrip(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    bf16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return (bf16.astype(np.uint32) << 16).view(np.float32).reshape(arr.shape)


def build_minimal_tokenizer_section(vocab_size: int) -> bytes:
    byte_to_tok = np.arange(256, dtype=np.uint32)
    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = bytes([tid]) if tid < 256 else b""
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.zeros(HT_SIZE, dtype=ht_dtype)
    ht_arr["rank"] = 0xFFFFFFFF
    ht_bytes = ht_arr.tobytes()

    off_b2t = TOK_HEADER_SIZE
    off_offs = align64(off_b2t + byte_to_tok.nbytes)
    off_bytes = align64(off_offs + tok_offsets.nbytes)
    off_ht = align64(off_bytes + len(tok_bytes))
    total = align64(off_ht + len(ht_bytes))

    buf = bytearray(total)
    struct.pack_into("<QQQQ", buf, 0, off_b2t, off_offs, off_bytes, off_ht)
    buf[off_b2t : off_b2t + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_offs : off_offs + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_bytes : off_bytes + len(tok_bytes)] = tok_bytes
    buf[off_ht : off_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


def generate_synthetic_qwen3_next(seed: int = 2026):
    rng = np.random.default_rng(seed)
    cfg = {
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "partial_rotary_factor": 0.25,
        "rotary_dim": 16,
        "rope_theta": 10000000.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 512,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "norm_topk_prob": True,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "vocab_size": 512,
        "eos_1": 510,
        "eos_2": 511,
        "tie_word_embeddings": False,
        "layer_types": [
            LAYER_TYPE_LINEAR_ATTN,
            LAYER_TYPE_LINEAR_ATTN,
            LAYER_TYPE_LINEAR_ATTN,
            LAYER_TYPE_FULL_ATTN,
        ],
    }

    dim = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    lin_kh = cfg["linear_num_key_heads"]
    lin_vh = cfg["linear_num_value_heads"]
    lin_kd = cfg["linear_key_head_dim"]
    lin_vd = cfg["linear_value_head_dim"]
    conv_k = cfg["linear_conv_kernel_dim"]
    key_dim = lin_kh * lin_kd
    val_dim = lin_vh * lin_vd
    conv_dim = 2 * key_dim + val_dim
    qkvz_dim = 2 * key_dim + 2 * val_dim
    n_experts = cfg["num_experts"]
    moe_hid = cfg["moe_intermediate_size"]
    shared_hid = cfg["shared_expert_intermediate_size"]
    vocab_size = cfg["vocab_size"]

    def bf16_rand(shape, std, mean=0.0):
        return f32_to_bf16_roundtrip(rng.normal(mean, std, size=shape).astype(np.float32))

    # HF checkpoint-convention weights (with zero-centered RMSNorm and interleaved projections)
    w = {
        "model.embed_tokens.weight": bf16_rand((vocab_size, dim), 0.50),
        "lm_head.weight": bf16_rand((vocab_size, dim), 0.10),
        "model.norm.weight": bf16_rand((dim,), 0.05, mean=0.0),
    }

    v_per_k = lin_vh // lin_kh
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}"
        w[f"{p}.input_layernorm.weight"] = bf16_rand((dim,), 0.05, mean=0.0)
        w[f"{p}.post_attention_layernorm.weight"] = bf16_rand((dim,), 0.05, mean=0.0)

        if cfg["layer_types"][l] == LAYER_TYPE_LINEAR_ATTN:
            # HF interleaved [lin_kh, 2*lin_kd + 2*v_per_k*lin_vd, dim]
            w[f"{p}.linear_attn.in_proj_qkvz.weight"] = bf16_rand((qkvz_dim, dim), 0.04)
            w[f"{p}.linear_attn.in_proj_ba.weight"] = bf16_rand((2 * lin_vh, dim), 0.06)
            w[f"{p}.linear_attn.conv1d.weight"] = bf16_rand((conv_dim, 1, conv_k), 0.12)
            w[f"{p}.linear_attn.A_log"] = f32_to_bf16_roundtrip(rng.uniform(-1.5, 0.5, size=(lin_vh,)).astype(np.float32))
            w[f"{p}.linear_attn.dt_bias"] = f32_to_bf16_roundtrip(rng.uniform(-0.5, 0.5, size=(lin_vh,)).astype(np.float32))
            # Verbatim 1-centered RMSNormGated weight
            w[f"{p}.linear_attn.norm.weight"] = bf16_rand((lin_vd,), 0.05, mean=1.0)
            w[f"{p}.linear_attn.out_proj.weight"] = bf16_rand((dim, val_dim), 0.02)
        else:
            # HF interleaved [n_heads, 2, head_dim, dim]
            w[f"{p}.self_attn.q_proj.weight"] = bf16_rand((2 * q_dim, dim), 0.04)
            w[f"{p}.self_attn.k_proj.weight"] = bf16_rand((kv_dim, dim), 0.04)
            w[f"{p}.self_attn.v_proj.weight"] = bf16_rand((kv_dim, dim), 0.04)
            w[f"{p}.self_attn.o_proj.weight"] = bf16_rand((dim, q_dim), 0.02)
            w[f"{p}.self_attn.q_norm.weight"] = bf16_rand((head_dim,), 0.05, mean=0.0)
            w[f"{p}.self_attn.k_norm.weight"] = bf16_rand((head_dim,), 0.05, mean=0.0)

        w[f"{p}.mlp.gate.weight"] = bf16_rand((n_experts, dim), 0.25)
        w[f"{p}.mlp.shared_expert_gate.weight"] = bf16_rand((1, dim), 0.15)
        w[f"{p}.mlp.shared_expert.gate_proj.weight"] = bf16_rand((shared_hid, dim), 0.04)
        w[f"{p}.mlp.shared_expert.up_proj.weight"] = bf16_rand((shared_hid, dim), 0.04)
        w[f"{p}.mlp.shared_expert.down_proj.weight"] = bf16_rand((dim, shared_hid), 0.02)
        for e in range(n_experts):
            ep = f"{p}.mlp.experts.{e}"
            w[f"{ep}.gate_proj.weight"] = bf16_rand((moe_hid, dim), 0.04)
            w[f"{ep}.up_proj.weight"] = bf16_rand((moe_hid, dim), 0.04)
            w[f"{ep}.down_proj.weight"] = bf16_rand((dim, moe_hid), 0.02)

    assert v_per_k * lin_kh == lin_vh
    return cfg, w


def reorder_qkvz_hf_to_v4(w_hf: np.ndarray, lin_kh: int, lin_kd: int, lin_vh: int, lin_vd: int) -> np.ndarray:
    v_per_k = lin_vh // lin_kh
    dim = w_hf.shape[1]
    g = w_hf.reshape(lin_kh, 2 * lin_kd + 2 * v_per_k * lin_vd, dim)
    wq = g[:, :lin_kd, :].reshape(lin_kh * lin_kd, dim)
    wk = g[:, lin_kd : 2 * lin_kd, :].reshape(lin_kh * lin_kd, dim)
    wv = g[:, 2 * lin_kd : 2 * lin_kd + v_per_k * lin_vd, :].reshape(lin_vh * lin_vd, dim)
    wz = g[:, 2 * lin_kd + v_per_k * lin_vd :, :].reshape(lin_vh * lin_vd, dim)
    return np.ascontiguousarray(np.concatenate([wq, wk, wv, wz], axis=0))


def reorder_ba_hf_to_v4(w_hf: np.ndarray, lin_kh: int, lin_vh: int) -> np.ndarray:
    v_per_k = lin_vh // lin_kh
    dim = w_hf.shape[1]
    g = w_hf.reshape(lin_kh, 2 * v_per_k, dim)
    wb = g[:, :v_per_k, :].reshape(lin_vh, dim)
    wa = g[:, v_per_k:, :].reshape(lin_vh, dim)
    return np.ascontiguousarray(np.concatenate([wb, wa], axis=0))


def reorder_q_gate_hf_to_v4(w_hf: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    dim = w_hf.shape[1]
    g = w_hf.reshape(n_heads, 2, head_dim, dim)
    wq = g[:, 0, :, :].reshape(n_heads * head_dim, dim)
    wg = g[:, 1, :, :].reshape(n_heads * head_dim, dim)
    return np.ascontiguousarray(np.concatenate([wq, wg], axis=0))


def write_asmbin_v4(out_path: str, cfg: dict, w: dict, max_seq_len: int = 512):
    dim = cfg["hidden_size"]
    moe_hid = cfg["moe_intermediate_size"]
    shared_hid = cfg["shared_expert_intermediate_size"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    rotary_dim = cfg["rotary_dim"]
    vocab_size = cfg["vocab_size"]
    lin_kh = cfg["linear_num_key_heads"]
    lin_vh = cfg["linear_num_value_heads"]
    lin_kd = cfg["linear_key_head_dim"]
    lin_vd = cfg["linear_value_head_dim"]
    conv_k = cfg["linear_conv_kernel_dim"]
    n_experts = cfg["num_experts"]
    top_k = cfg["num_experts_per_tok"]
    layer_types = cfg["layer_types"]

    flags = (
        FLAG_QK_NORM
        | FLAG_FP16_SCALES
        | FLAG_Q4_0
        | FLAG_NORM_TOPK_PROB
        | FLAG_MOE
        | FLAG_LM_HEAD_Q8
        | FLAG_EMB_Q8
        | FLAG_KV_FP16
        | FLAG_HYBRID_DELTANET
        | FLAG_SHARED_EXPERT
        | FLAG_ATTN_GATE
        | FLAG_RMSNORM_PREADDED
    )

    tok_section = build_minimal_tokenizer_section(vocab_size)
    off_layer_offsets = HEADER_V4_SIZE
    off_layer_types = align64(off_layer_offsets + 8 * n_layers)
    off_tokenizer = align64(off_layer_types + n_layers)
    off_embed = align64(off_tokenizer + len(tok_section))

    emb_bytes = quantize_q8_0_matrix(w["model.embed_tokens.weight"])
    off_lm_head = align64(off_embed + len(emb_bytes))
    lmh_bytes = quantize_q8_0_matrix(w["lm_head.weight"])
    off_layers = align64(off_lm_head + len(lmh_bytes))

    layer_blobs = []
    layer_offsets = []
    cur_off = off_layers

    for l in range(n_layers):
        p = f"model.layers.{l}"
        layer_offsets.append(cur_off)
        blob = bytearray()

        def append_aligned(data: bytes, align: bool = True):
            if align:
                pad = align64(len(blob)) - len(blob)
                if pad:
                    blob.extend(b"\x00" * pad)
            blob.extend(data)

        if layer_types[l] == LAYER_TYPE_LINEAR_ATTN:
            append_aligned((np.float32(1.0) + w[f"{p}.input_layernorm.weight"]).astype("<f4").tobytes(), False)
            append_aligned((np.float32(1.0) + w[f"{p}.post_attention_layernorm.weight"]).astype("<f4").tobytes(), False)
            append_aligned(w[f"{p}.linear_attn.norm.weight"].astype("<f4").tobytes(), False)
            append_aligned(w[f"{p}.linear_attn.A_log"].astype("<f4").tobytes(), False)
            append_aligned(w[f"{p}.linear_attn.dt_bias"].astype("<f4").tobytes(), False)

            conv_v4 = np.ascontiguousarray(w[f"{p}.linear_attn.conv1d.weight"][:, 0, :].T, dtype="<f4")
            append_aligned(conv_v4.tobytes(), True)

            ba_v4 = reorder_ba_hf_to_v4(w[f"{p}.linear_attn.in_proj_ba.weight"], lin_kh, lin_vh)
            append_aligned(ba_v4.astype("<f4").tobytes(), True)

            qkvz_v4 = reorder_qkvz_hf_to_v4(w[f"{p}.linear_attn.in_proj_qkvz.weight"], lin_kh, lin_kd, lin_vh, lin_vd)
            append_aligned(quantize_q4_0_matrix(qkvz_v4), True)
            append_aligned(quantize_q4_0_matrix(w[f"{p}.linear_attn.out_proj.weight"]), True)
        else:
            append_aligned((np.float32(1.0) + w[f"{p}.input_layernorm.weight"]).astype("<f4").tobytes(), False)
            append_aligned((np.float32(1.0) + w[f"{p}.self_attn.q_norm.weight"]).astype("<f4").tobytes(), False)
            append_aligned((np.float32(1.0) + w[f"{p}.self_attn.k_norm.weight"]).astype("<f4").tobytes(), False)
            append_aligned((np.float32(1.0) + w[f"{p}.post_attention_layernorm.weight"]).astype("<f4").tobytes(), False)

            q_v4 = reorder_q_gate_hf_to_v4(w[f"{p}.self_attn.q_proj.weight"], n_heads, head_dim)
            append_aligned(quantize_q4_0_matrix(q_v4), True)
            # Zero gap before k_proj and v_proj (fused matmul)
            append_aligned(quantize_q4_0_matrix(w[f"{p}.self_attn.k_proj.weight"]), False)
            append_aligned(quantize_q4_0_matrix(w[f"{p}.self_attn.v_proj.weight"]), False)
            append_aligned(quantize_q4_0_matrix(w[f"{p}.self_attn.o_proj.weight"]), True)

        # Shared MoE + Shared Expert tail
        append_aligned(w[f"{p}.mlp.gate.weight"].astype("<f4").tobytes(), True)
        append_aligned(w[f"{p}.mlp.shared_expert_gate.weight"].reshape(-1).astype("<f4").tobytes(), True)
        append_aligned(quantize_q4_0_matrix(w[f"{p}.mlp.shared_expert.gate_proj.weight"]), True)
        append_aligned(quantize_q4_0_matrix(w[f"{p}.mlp.shared_expert.up_proj.weight"]), False)
        append_aligned(quantize_q4_0_matrix(w[f"{p}.mlp.shared_expert.down_proj.weight"]), True)

        # Align before experts[0]
        pad = align64(len(blob)) - len(blob)
        if pad:
            blob.extend(b"\x00" * pad)

        for e in range(n_experts):
            ep = f"{p}.mlp.experts.{e}"
            eb = bytearray()
            eb.extend(quantize_q4_0_matrix(w[f"{ep}.gate_proj.weight"]))
            eb.extend(quantize_q4_0_matrix(w[f"{ep}.up_proj.weight"]))
            pad_down = align64(len(eb)) - len(eb)
            if pad_down:
                eb.extend(b"\x00" * pad_down)
            eb.extend(quantize_q4_0_matrix(w[f"{ep}.down_proj.weight"]))
            pad_end = align64(len(eb)) - len(eb)
            if pad_end:
                eb.extend(b"\x00" * pad_end)
            blob.extend(eb)

        pad_layer = align64(len(blob)) - len(blob)
        if pad_layer:
            blob.extend(b"\x00" * pad_layer)
        layer_blobs.append(bytes(blob))
        cur_off += len(blob)

    off_final_norm = align64(cur_off)
    final_norm_bytes = (np.float32(1.0) + w["model.norm.weight"]).astype("<f4").tobytes()
    file_size = align64(off_final_norm + len(final_norm_bytes))

    hdr = struct.pack(
        HEADER_V4_FMT,
        ASMBIN_MAGIC,
        ASMBIN_VERSION_V4,
        dim,
        moe_hid,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        vocab_size,
        max_seq_len,
        float(cfg["rms_norm_eps"]),
        float(cfg["rope_theta"]),
        cfg["eos_1"],
        cfg["eos_2"],
        HT_MASK,
        flags,
        off_tokenizer,
        off_embed,
        off_layers,
        0,  # layer_stride unused in v4
        off_final_norm,
        file_size,
        off_lm_head,
        n_experts,
        top_k,
        cfg["full_attention_interval"],
        rotary_dim,
        lin_kh,
        lin_vh,
        lin_kd,
        lin_vd,
        conv_k,
        shared_hid,
        off_layer_offsets,
        off_layer_types,
        0,  # ba_quant = F32
        b"\x00" * 76,
    )
    assert len(hdr) == HEADER_V4_SIZE

    out_buf = bytearray(file_size)
    out_buf[0:HEADER_V4_SIZE] = hdr
    struct.pack_into(f"<{n_layers}Q", out_buf, off_layer_offsets, *layer_offsets)
    struct.pack_into(f"<{n_layers}B", out_buf, off_layer_types, *layer_types)
    out_buf[off_tokenizer : off_tokenizer + len(tok_section)] = tok_section
    out_buf[off_embed : off_embed + len(emb_bytes)] = emb_bytes
    out_buf[off_lm_head : off_lm_head + len(lmh_bytes)] = lmh_bytes
    for l, lb in enumerate(layer_blobs):
        out_buf[layer_offsets[l] : layer_offsets[l] + len(lb)] = lb
    out_buf[off_final_norm : off_final_norm + len(final_norm_bytes)] = final_norm_bytes

    with open(out_path, "wb") as f:
        f.write(out_buf)


def load_asmbin_v4_dequant(path: str):
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            buf = memoryview(mm)
            hdr = struct.unpack_from(HEADER_V4_FMT, buf, 0)
            assert hdr[0] == ASMBIN_MAGIC and hdr[1] == ASMBIN_VERSION_V4
            (
                _,
                _,
                dim,
                moe_hid,
                n_layers,
                n_heads,
                n_kv_heads,
                head_dim,
                vocab_size,
                max_seq_len,
                rms_eps,
                rope_theta,
                eos_1,
                eos_2,
                _,
                flags,
                _,
                off_embed,
                _,
                _,
                off_final_norm,
                _,
                off_lm_head,
                n_experts,
                top_k,
                full_attn_interval,
                rotary_dim,
                lin_kh,
                lin_vh,
                lin_kd,
                lin_vd,
                conv_k,
                shared_hid,
                off_layer_offsets,
                off_layer_types,
                ba_quant,
                _,
            ) = hdr

            layer_offsets = list(struct.unpack_from(f"<{n_layers}Q", buf, off_layer_offsets))
            layer_types = list(struct.unpack_from(f"<{n_layers}B", buf, off_layer_types))
            q_dim = n_heads * head_dim
            kv_dim = n_kv_heads * head_dim
            key_dim = lin_kh * lin_kd
            val_dim = lin_vh * lin_vd
            conv_dim = 2 * key_dim + val_dim
            qkvz_dim = 2 * key_dim + 2 * val_dim

            weights = {
                "model.embed_tokens.weight": dequant_q8_0_matrix(buf, off_embed, vocab_size, dim),
                "lm_head.weight": dequant_q8_0_matrix(buf, off_lm_head, vocab_size, dim),
                "model.norm.weight": np.frombuffer(buf, dtype="<f4", count=dim, offset=off_final_norm).copy(),
            }

            dim_stride = row_stride(dim, "q4_0")
            qdim_stride = row_stride(q_dim, "q4_0")
            hid_stride = row_stride(moe_hid, "q4_0")
            shid_stride = row_stride(shared_hid, "q4_0")
            val_stride = row_stride(val_dim, "q4_0")

            for l in range(n_layers):
                pos = layer_offsets[l]
                p = f"model.layers.{l}"
                if layer_types[l] == LAYER_TYPE_LINEAR_ATTN:
                    weights[f"{p}.input_layernorm.weight"] = np.frombuffer(buf, dtype="<f4", count=dim, offset=pos).copy()
                    pos += dim * 4
                    weights[f"{p}.post_attention_layernorm.weight"] = np.frombuffer(buf, dtype="<f4", count=dim, offset=pos).copy()
                    pos += dim * 4
                    weights[f"{p}.linear_attn.norm.weight"] = np.frombuffer(buf, dtype="<f4", count=lin_vd, offset=pos).copy()
                    pos += lin_vd * 4
                    weights[f"{p}.linear_attn.A_log"] = np.frombuffer(buf, dtype="<f4", count=lin_vh, offset=pos).copy()
                    pos += lin_vh * 4
                    weights[f"{p}.linear_attn.dt_bias"] = np.frombuffer(buf, dtype="<f4", count=lin_vh, offset=pos).copy()
                    pos += lin_vh * 4

                    pos = align64(pos)
                    weights[f"{p}.linear_attn.conv1d.weight"] = np.frombuffer(
                        buf, dtype="<f4", count=conv_k * conv_dim, offset=pos
                    ).reshape(conv_k, conv_dim).copy()
                    pos += conv_k * conv_dim * 4

                    pos = align64(pos)
                    assert ba_quant == 0
                    weights[f"{p}.linear_attn.in_proj_ba.weight"] = np.frombuffer(
                        buf, dtype="<f4", count=2 * lin_vh * dim, offset=pos
                    ).reshape(2 * lin_vh, dim).copy()
                    pos += 2 * lin_vh * dim * 4

                    pos = align64(pos)
                    weights[f"{p}.linear_attn.in_proj_qkvz.weight"] = dequant_q4_0_matrix(buf, pos, qkvz_dim, dim)
                    pos += qkvz_dim * dim_stride

                    pos = align64(pos)
                    weights[f"{p}.linear_attn.out_proj.weight"] = dequant_q4_0_matrix(buf, pos, dim, val_dim)
                    pos += dim * val_stride
                else:
                    weights[f"{p}.input_layernorm.weight"] = np.frombuffer(buf, dtype="<f4", count=dim, offset=pos).copy()
                    pos += dim * 4
                    weights[f"{p}.self_attn.q_norm.weight"] = np.frombuffer(buf, dtype="<f4", count=head_dim, offset=pos).copy()
                    pos += head_dim * 4
                    weights[f"{p}.self_attn.k_norm.weight"] = np.frombuffer(buf, dtype="<f4", count=head_dim, offset=pos).copy()
                    pos += head_dim * 4
                    weights[f"{p}.post_attention_layernorm.weight"] = np.frombuffer(buf, dtype="<f4", count=dim, offset=pos).copy()
                    pos += dim * 4

                    pos = align64(pos)
                    weights[f"{p}.self_attn.q_proj.weight"] = dequant_q4_0_matrix(buf, pos, 2 * q_dim, dim)
                    pos += 2 * q_dim * dim_stride
                    weights[f"{p}.self_attn.k_proj.weight"] = dequant_q4_0_matrix(buf, pos, kv_dim, dim)
                    pos += kv_dim * dim_stride
                    weights[f"{p}.self_attn.v_proj.weight"] = dequant_q4_0_matrix(buf, pos, kv_dim, dim)
                    pos += kv_dim * dim_stride

                    pos = align64(pos)
                    weights[f"{p}.self_attn.o_proj.weight"] = dequant_q4_0_matrix(buf, pos, dim, q_dim)
                    pos += dim * qdim_stride

                pos = align64(pos)
                weights[f"{p}.mlp.gate.weight"] = np.frombuffer(
                    buf, dtype="<f4", count=n_experts * dim, offset=pos
                ).reshape(n_experts, dim).copy()
                pos += n_experts * dim * 4

                pos = align64(pos)
                weights[f"{p}.mlp.shared_expert_gate.weight"] = np.frombuffer(
                    buf, dtype="<f4", count=dim, offset=pos
                ).copy()
                pos += dim * 4

                pos = align64(pos)
                weights[f"{p}.mlp.shared_expert.gate_proj.weight"] = dequant_q4_0_matrix(buf, pos, shared_hid, dim)
                pos += shared_hid * dim_stride
                weights[f"{p}.mlp.shared_expert.up_proj.weight"] = dequant_q4_0_matrix(buf, pos, shared_hid, dim)
                pos += shared_hid * dim_stride

                pos = align64(pos)
                weights[f"{p}.mlp.shared_expert.down_proj.weight"] = dequant_q4_0_matrix(buf, pos, dim, shared_hid)
                pos += dim * shid_stride

                pos = align64(pos)
                exp_down_off = align64(2 * moe_hid * dim_stride)
                exp_stride = align64(exp_down_off + dim * hid_stride)
                for e in range(n_experts):
                    ebase = pos + e * exp_stride
                    ep = f"{p}.mlp.experts.{e}"
                    weights[f"{ep}.gate_proj.weight"] = dequant_q4_0_matrix(buf, ebase, moe_hid, dim)
                    weights[f"{ep}.up_proj.weight"] = dequant_q4_0_matrix(buf, ebase + moe_hid * dim_stride, moe_hid, dim)
                    weights[f"{ep}.down_proj.weight"] = dequant_q4_0_matrix(buf, ebase + exp_down_off, dim, moe_hid)

            cfg = {
                "hidden_size": dim,
                "moe_intermediate_size": moe_hid,
                "shared_expert_intermediate_size": shared_hid,
                "num_hidden_layers": n_layers,
                "full_attention_interval": full_attn_interval,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv_heads,
                "head_dim": head_dim,
                "rotary_dim": rotary_dim,
                "vocab_size": vocab_size,
                "max_position_embeddings": max_seq_len,
                "rms_norm_eps": rms_eps,
                "rope_theta": rope_theta,
                "linear_num_key_heads": lin_kh,
                "linear_num_value_heads": lin_vh,
                "linear_key_head_dim": lin_kd,
                "linear_value_head_dim": lin_vd,
                "linear_conv_kernel_dim": conv_k,
                "num_experts": n_experts,
                "num_experts_per_tok": top_k,
                "norm_topk_prob": bool(flags & FLAG_NORM_TOPK_PROB),
                "eos_1": eos_1,
                "eos_2": eos_2,
                "layer_types": layer_types,
            }
            buf.release()
            return cfg, weights
        finally:
            mm.close()


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ss = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(ss + np.float32(eps))
    return (x * inv * w).astype(np.float32)


def sigmoid_f32(x):
    x64 = np.asarray(x, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-np.clip(x64, -80.0, 80.0)))).astype(np.float32)


def silu_f32(x: np.ndarray) -> np.ndarray:
    return (x * sigmoid_f32(x)).astype(np.float32)


def softmax_f32(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp((x - m).astype(np.float32)).astype(np.float32)
    return (e / np.sum(e, dtype=np.float32)).astype(np.float32)


def l2norm_f32(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ss = np.sum(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(ss + np.float32(eps))
    return (x * inv).astype(np.float32)


class Qwen3NextRefRunner:
    """Stateful pure-NumPy Qwen3-Next evaluator supporting HF-layout and v4-layout weights."""

    def __init__(self, cfg: dict, weights: dict, is_v4_preadded: bool, kv_fp16: bool, max_seq: int = 512):
        self.cfg = cfg
        self.w = weights
        self.is_v4 = is_v4_preadded
        self.kv_fp16 = kv_fp16
        self.max_seq = max_seq

        self.dim = cfg["hidden_size"]
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.rotary_dim = cfg["rotary_dim"]
        self.eps = cfg["rms_norm_eps"]
        self.theta = cfg["rope_theta"]
        self.lin_kh = cfg["linear_num_key_heads"]
        self.lin_vh = cfg["linear_num_value_heads"]
        self.lin_kd = cfg["linear_key_head_dim"]
        self.lin_vd = cfg["linear_value_head_dim"]
        self.conv_k = cfg["linear_conv_kernel_dim"]
        self.n_experts = cfg["num_experts"]
        self.top_k = cfg["num_experts_per_tok"]
        self.norm_topk = cfg["norm_topk_prob"]
        self.layer_types = cfg["layer_types"]

        self.full_idx_map = {}
        self.lin_idx_map = {}
        fc = lc = 0
        for l, lt in enumerate(self.layer_types):
            if lt == LAYER_TYPE_FULL_ATTN:
                self.full_idx_map[l] = fc
                fc += 1
            else:
                self.lin_idx_map[l] = lc
                lc += 1
        self.n_full = fc
        self.n_lin = lc

        self.inv_freq = 1.0 / (self.theta ** (np.arange(0, self.rotary_dim, 2, dtype=np.float64) / self.rotary_dim))
        self.reset_state()

    def reset_state(self):
        kv_dtype = np.float16 if self.kv_fp16 else np.float32
        self.k_cache = np.zeros((self.n_full, self.max_seq, self.n_kv_heads, self.head_dim), dtype=kv_dtype)
        self.v_cache = np.zeros((self.n_full, self.max_seq, self.n_kv_heads, self.head_dim), dtype=kv_dtype)
        conv_dim = 2 * self.lin_kh * self.lin_kd + self.lin_vh * self.lin_vd
        self.conv_state = np.zeros((self.n_lin, self.conv_k - 1, conv_dim), dtype=np.float32)
        self.rec_state = np.zeros((self.n_lin, self.lin_vh, self.lin_kd, self.lin_vd), dtype=np.float32)
        self.pos = 0

    def _norm_w(self, name: str) -> np.ndarray:
        w = self.w[name]
        return w if self.is_v4 else (np.float32(1.0) + w)

    def step(self, tok_id: int, compute_logits: bool):
        pos = self.pos
        self.pos += 1
        x = self.w["model.embed_tokens.weight"][tok_id].astype(np.float32, copy=True)

        angles = pos * self.inv_freq
        cos_v = np.cos(angles).astype(np.float32)[None, :]
        sin_v = np.sin(angles).astype(np.float32)[None, :]
        half_rot = self.rotary_dim // 2

        for l in range(self.n_layers):
            p = f"model.layers.{l}"
            h = rmsnorm(x, self._norm_w(f"{p}.input_layernorm.weight"), self.eps)

            if self.layer_types[l] == LAYER_TYPE_LINEAR_ATTN:
                li = self.lin_idx_map[l]
                key_dim = self.lin_kh * self.lin_kd
                val_dim = self.lin_vh * self.lin_vd
                conv_dim = 2 * key_dim + val_dim

                qkvz = (self.w[f"{p}.linear_attn.in_proj_qkvz.weight"] @ h).astype(np.float32)
                ba = (self.w[f"{p}.linear_attn.in_proj_ba.weight"] @ h).astype(np.float32)

                if self.is_v4:
                    u = qkvz[:conv_dim]
                    z = qkvz[conv_dim:].reshape(self.lin_vh, self.lin_vd)
                    b = ba[: self.lin_vh]
                    a = ba[self.lin_vh :]
                    conv_w = self.w[f"{p}.linear_attn.conv1d.weight"]  # [conv_k, conv_dim]
                else:
                    v_per_k = self.lin_vh // self.lin_kh
                    g_qkvz = qkvz.reshape(self.lin_kh, 2 * self.lin_kd + 2 * v_per_k * self.lin_vd)
                    q_raw = g_qkvz[:, : self.lin_kd].reshape(-1)
                    k_raw = g_qkvz[:, self.lin_kd : 2 * self.lin_kd].reshape(-1)
                    v_raw = g_qkvz[:, 2 * self.lin_kd : 2 * self.lin_kd + v_per_k * self.lin_vd].reshape(-1)
                    z = g_qkvz[:, 2 * self.lin_kd + v_per_k * self.lin_vd :].reshape(self.lin_vh, self.lin_vd)
                    u = np.concatenate([q_raw, k_raw, v_raw], axis=0)
                    g_ba = ba.reshape(self.lin_kh, 2 * v_per_k)
                    b = g_ba[:, :v_per_k].reshape(-1)
                    a = g_ba[:, v_per_k:].reshape(-1)
                    conv_w = self.w[f"{p}.linear_attn.conv1d.weight"][:, 0, :].T

                # Causal depthwise conv1d + SiLU
                y_conv = np.zeros(conv_dim, dtype=np.float32)
                for k in range(self.conv_k - 1):
                    y_conv += self.conv_state[li, k] * conv_w[k]
                y_conv += u * conv_w[self.conv_k - 1]
                for k in range(self.conv_k - 2):
                    self.conv_state[li, k] = self.conv_state[li, k + 1]
                self.conv_state[li, self.conv_k - 2] = u
                y_conv = silu_f32(y_conv)

                q = y_conv[:key_dim].reshape(self.lin_kh, self.lin_kd)
                k = y_conv[key_dim : 2 * key_dim].reshape(self.lin_kh, self.lin_kd)
                v = y_conv[2 * key_dim :].reshape(self.lin_vh, self.lin_vd)

                # Decay and beta
                beta = sigmoid_f32(b)
                dt_in = a.astype(np.float64) + self.w[f"{p}.linear_attn.dt_bias"].astype(np.float64)
                sp = np.where(dt_in > 20.0, dt_in, np.log1p(np.exp(np.clip(dt_in, -80.0, 20.0))))
                g = -np.exp(self.w[f"{p}.linear_attn.A_log"].astype(np.float64)) * sp
                alpha = np.exp(g).astype(np.float32)

                # L2 norm (sum of squares + 1e-6) and q scaling
                q = l2norm_f32(q, 1e-6) * np.float32(1.0 / math.sqrt(self.lin_kd))
                k = l2norm_f32(k, 1e-6)

                # Recurrent state update per v_head
                o = np.zeros((self.lin_vh, self.lin_vd), dtype=np.float32)
                for vh in range(self.lin_vh):
                    kh = (vh * self.lin_kh) // self.lin_vh
                    S = self.rec_state[li, vh] * alpha[vh]
                    kv_mem = np.sum(S * k[kh][:, None], axis=0)
                    delta = (v[vh] - kv_mem) * beta[vh]
                    S = S + k[kh][:, None] * delta[None, :]
                    self.rec_state[li, vh] = S
                    o[vh] = np.sum(S * q[kh][:, None], axis=0)

                # RMSNormGated (verbatim norm weight!)
                o = rmsnorm(o, self.w[f"{p}.linear_attn.norm.weight"], self.eps) * silu_f32(z)
                x = x + (self.w[f"{p}.linear_attn.out_proj.weight"] @ o.reshape(-1)).astype(np.float32)
            else:
                fi = self.full_idx_map[l]
                q_dim = self.n_heads * self.head_dim
                q_all = (self.w[f"{p}.self_attn.q_proj.weight"] @ h).astype(np.float32)
                if self.is_v4:
                    q = q_all[:q_dim].reshape(self.n_heads, self.head_dim)
                    gate = q_all[q_dim:]
                else:
                    qg = q_all.reshape(self.n_heads, 2, self.head_dim)
                    q = qg[:, 0, :]
                    gate = qg[:, 1, :].reshape(-1)

                k = (self.w[f"{p}.self_attn.k_proj.weight"] @ h).reshape(self.n_kv_heads, self.head_dim)
                v = (self.w[f"{p}.self_attn.v_proj.weight"] @ h).reshape(self.n_kv_heads, self.head_dim)

                q = rmsnorm(q, self._norm_w(f"{p}.self_attn.q_norm.weight"), self.eps)
                k = rmsnorm(k, self._norm_w(f"{p}.self_attn.k_norm.weight"), self.eps)

                # Partial RoPE on [0 : rotary_dim]
                q_rot = q[:, : self.rotary_dim]
                q1, q2 = q_rot[:, :half_rot], q_rot[:, half_rot:]
                q[:, : self.rotary_dim] = np.concatenate([q1 * cos_v - q2 * sin_v, q2 * cos_v + q1 * sin_v], axis=-1)

                k_rot = k[:, : self.rotary_dim]
                k1, k2 = k_rot[:, :half_rot], k_rot[:, half_rot:]
                k[:, : self.rotary_dim] = np.concatenate([k1 * cos_v - k2 * sin_v, k2 * cos_v + k1 * sin_v], axis=-1)

                if self.kv_fp16:
                    self.k_cache[fi, pos] = k.astype(np.float16)
                    self.v_cache[fi, pos] = v.astype(np.float16)
                else:
                    self.k_cache[fi, pos] = k
                    self.v_cache[fi, pos] = v

                gqa_group = self.n_heads // self.n_kv_heads
                scale = np.float32(1.0 / math.sqrt(self.head_dim))
                att_out = np.zeros((self.n_heads, self.head_dim), dtype=np.float32)
                for head in range(self.n_heads):
                    kv_h = head // gqa_group
                    k_past = self.k_cache[fi, : pos + 1, kv_h].astype(np.float32)
                    v_past = self.v_cache[fi, : pos + 1, kv_h].astype(np.float32)
                    scores = (k_past @ q[head]) * scale
                    probs = softmax_f32(scores)
                    att_out[head] = probs @ v_past

                att_gated = att_out.reshape(-1) * sigmoid_f32(gate)
                x = x + (self.w[f"{p}.self_attn.o_proj.weight"] @ att_gated).astype(np.float32)

            # Sparse MoE + Gated Shared Expert
            h2 = rmsnorm(x, self._norm_w(f"{p}.post_attention_layernorm.weight"), self.eps)
            router_logits = (self.w[f"{p}.mlp.gate.weight"] @ h2).astype(np.float32)
            router_probs = softmax_f32(router_logits)

            order = np.argsort(-router_probs, kind="stable")
            topk_ids = order[: self.top_k]
            topk_w = router_probs[topk_ids].astype(np.float32)
            if self.norm_topk and np.sum(topk_w) > 0:
                topk_w = topk_w / np.sum(topk_w, dtype=np.float32)

            moe_out = np.zeros(self.dim, dtype=np.float32)
            for j in range(self.top_k):
                eid = int(topk_ids[j])
                ep = f"{p}.mlp.experts.{eid}"
                eg = (self.w[f"{ep}.gate_proj.weight"] @ h2).astype(np.float32)
                eu = (self.w[f"{ep}.up_proj.weight"] @ h2).astype(np.float32)
                eo = (self.w[f"{ep}.down_proj.weight"] @ (silu_f32(eg) * eu)).astype(np.float32)
                moe_out += topk_w[j] * eo

            sg = (self.w[f"{p}.mlp.shared_expert.gate_proj.weight"] @ h2).astype(np.float32)
            su = (self.w[f"{p}.mlp.shared_expert.up_proj.weight"] @ h2).astype(np.float32)
            so = (self.w[f"{p}.mlp.shared_expert.down_proj.weight"] @ (silu_f32(sg) * su)).astype(np.float32)
            sg_w = self.w[f"{p}.mlp.shared_expert_gate.weight"].reshape(-1)
            g_shared = sigmoid_f32(np.dot(sg_w, h2))
            moe_out += g_shared * so

            x = x + moe_out

        if not compute_logits:
            return None
        x = rmsnorm(x, self._norm_w("model.norm.weight"), self.eps)
        return (self.w["lm_head.weight"] @ x).astype(np.float32)

    def run_turn(self, prompt_ids: list[int], n_gen: int, close_unfed: bool = True):
        prefill_logits = None
        for idx, tid in enumerate(prompt_ids):
            is_last = idx == len(prompt_ids) - 1
            lg = self.step(tid, is_last)
            if is_last:
                prefill_logits = lg

        gen = []
        next_tok = int(np.argmax(prefill_logits))
        for s in range(n_gen):
            gen.append(next_tok)
            if s == n_gen - 1:
                if close_unfed:
                    self.step(next_tok, False)
                break
            lg = self.step(next_tok, True)
            next_tok = int(np.argmax(lg))
        return prefill_logits, gen


def metrics(a: np.ndarray, b: np.ndarray):
    diff = np.abs(a - b)
    cos = float(
        np.dot(a.astype(np.float64), b.astype(np.float64))
        / (np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64)))
    )
    return float(np.max(diff)), float(np.mean(diff)), cos


def run_asm_single(asm_bin: str, asmbin_path: str, tokens_csv: str, n_gen: int, threads: int):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        dump_path = tf.name
    try:
        cmd = [
            asm_bin,
            "-m",
            asmbin_path,
            "--tokens",
            tokens_csv,
            "-n",
            str(n_gen),
            "-t",
            str(threads),
            "--dump-logits",
            dump_path,
            "--print-tokens",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True)
        logits = np.fromfile(dump_path, dtype="<f4")
        stderr_txt = proc.stderr.decode("utf-8", errors="replace")
        gen_ids = None
        for line in stderr_txt.splitlines():
            if line.startswith("GEN_TOKENS:"):
                gen_ids = [int(x) for x in line.split(":", 1)[1].strip().split(",") if x]
        return logits, gen_ids, stderr_txt
    finally:
        if os.path.exists(dump_path):
            os.unlink(dump_path)


def run_asm_chat_turns(asm_bin: str, asmbin_path: str, script_lines: list[str], n_gen: int, threads: int):
    cmd = [
        asm_bin,
        "-m",
        asmbin_path,
        "--chat",
        "--raw",
        "-n",
        str(n_gen),
        "-t",
        str(threads),
        "--print-tokens",
    ]
    stdin_data = ("\n".join(script_lines) + "\n").encode("utf-8")
    proc = subprocess.run(cmd, input=stdin_data, capture_output=True, check=True)
    stderr_txt = proc.stderr.decode("utf-8", errors="replace")
    turns = []
    for line in stderr_txt.splitlines():
        if line.startswith("GEN_TOKENS:"):
            turns.append([int(x) for x in line.split(":", 1)[1].strip().split(",") if x])
    return turns, stderr_txt


def main():
    ap = argparse.ArgumentParser(description="Verify .asmbin v4 (Qwen3-Next) end-to-end")
    ap.add_argument("--asm-bin", default=None, help="Path to build/asm-llm (auto-detected if omitted)")
    ap.add_argument("--threads", type=int, default=12, help="Multi-thread count to compare against 1T")
    ap.add_argument("--n-gen", type=int, default=8)
    args = ap.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    asm_bin = args.asm_bin
    if asm_bin is None:
        cand = os.path.join(repo_root, "build", "asm-llm")
        if os.path.exists(cand) and os.name != "nt":
            asm_bin = cand

    prompt_ids = [10, 42, 105, 7, 200, 33]
    tokens_csv = ",".join(str(t) for t in prompt_ids)

    with tempfile.TemporaryDirectory() as tmpdir:
        asmbin_path = os.path.join(tmpdir, "test_qwen3_next_v4.asmbin")
        print("Generating synthetic 4-layer Qwen3-Next model (3 DeltaNet + 1 Gated Full Attn)...")
        fp32_cfg, fp32_weights = generate_synthetic_qwen3_next()
        write_asmbin_v4(asmbin_path, fp32_cfg, fp32_weights, max_seq_len=512)
        print(f"Wrote .asmbin v4: {os.path.getsize(asmbin_path):,} bytes")

        q_cfg, q_weights = load_asmbin_v4_dequant(asmbin_path)

        fp32_runner = Qwen3NextRefRunner(fp32_cfg, fp32_weights, is_v4_preadded=False, kv_fp16=False)
        q_runner = Qwen3NextRefRunner(q_cfg, q_weights, is_v4_preadded=True, kv_fp16=True)

        print("Running unquantized BF16->FP32 NumPy reference...")
        fp32_logits, fp32_gen = fp32_runner.run_turn(prompt_ids, args.n_gen, close_unfed=False)

        print("Running quantized .asmbin v4 NumPy reference...")
        q_logits, q_gen = q_runner.run_turn(prompt_ids, args.n_gen, close_unfed=False)

        max_d, mean_d, cos_q_fp32 = metrics(q_logits, fp32_logits)
        print(f"\n[Quantized v4 Ref vs Unquantized FP32 Ref]")
        print(f"  cosine_similarity: {cos_q_fp32:.7f} (max_abs={max_d:.5f}, mean_abs={mean_d:.5f})")
        print(f"  FP32 gen         : {fp32_gen}")
        print(f"  Quant v4 gen     : {q_gen}")
        assert cos_q_fp32 > 0.99, f"Quantized vs FP32 cosine {cos_q_fp32} <= 0.99"
        assert q_gen[0] == fp32_gen[0], f"Top-1 mismatch: {q_gen[0]} vs {fp32_gen[0]}"

        # Multi-turn + reset reference
        t1_ids = [ord("a"), ord("b"), ord("c")]
        t2_ids = [ord("x"), ord("y"), ord("z")]
        q_runner.reset_state()
        _, q_t1 = q_runner.run_turn(t1_ids, 4, close_unfed=True)
        _, q_t2 = q_runner.run_turn(t2_ids, 4, close_unfed=True)
        q_runner.reset_state()
        _, q_t3 = q_runner.run_turn(t1_ids, 4, close_unfed=True)
        assert q_t3 == q_t1, f"Reference reset mismatch: {q_t3} vs {q_t1}"
        assert q_t2 != q_t1

        if asm_bin and os.path.exists(asm_bin):
            print(f"\nRunning {asm_bin} single-turn (1T vs {args.threads}T)...")
            asm_1t_logits, asm_1t_gen, _ = run_asm_single(asm_bin, asmbin_path, tokens_csv, args.n_gen, 1)
            asm_mt_logits, asm_mt_gen, _ = run_asm_single(asm_bin, asmbin_path, tokens_csv, args.n_gen, args.threads)

            mt_max, _, mt_cos = metrics(asm_1t_logits, asm_mt_logits)
            q_max, q_mean, q_cos = metrics(asm_1t_logits, q_logits)
            f_max, f_mean, f_cos = metrics(asm_1t_logits, fp32_logits)

            print(f"[1T vs {args.threads}T bit-exactness]")
            print(f"  max_abs_diff     : {mt_max:.9f} (cos={mt_cos:.9f})")
            print(f"  1T gen           : {asm_1t_gen}")
            print(f"  {args.threads}T gen          : {asm_mt_gen}")

            print(f"\n[asm-llm vs Quantized .asmbin v4 Ref]")
            print(f"  cosine_similarity: {q_cos:.7f} (max_abs={q_max:.5f}, mean_abs={q_mean:.5f})")
            print(f"  greedy_match     : {asm_1t_gen == q_gen} ({sum(a==b for a,b in zip(asm_1t_gen, q_gen))}/{len(q_gen)})")

            print(f"\n[asm-llm vs Unquantized FP32 Ref]")
            print(f"  cosine_similarity: {f_cos:.7f} (max_abs={f_max:.5f}, mean_abs={f_mean:.5f})")
            print(f"  top1_match       : {int(np.argmax(asm_1t_logits)) == int(np.argmax(fp32_logits))}")

            assert mt_max == 0.0, f"1T vs {args.threads}T logits differ: max_abs={mt_max}"
            assert asm_1t_gen == asm_mt_gen, f"1T vs {args.threads}T tokens differ: {asm_1t_gen} vs {asm_mt_gen}"
            assert q_cos > 0.999, f"asm-llm vs Q4_0 v4 ref cosine {q_cos} <= 0.999"
            assert f_cos > 0.99, f"asm-llm vs FP32 ref cosine {f_cos} <= 0.99"
            assert asm_1t_gen == q_gen, f"Greedy sequence mismatch vs Q4_0 ref: asm={asm_1t_gen} vs q_ref={q_gen}"

            print(f"\nRunning {asm_bin} multi-turn + /clear state reset check (1T vs {args.threads}T)...")
            chat_script = ["abc", "xyz", "/clear", "abc", "/quit"]
            turns_1t, _ = run_asm_chat_turns(asm_bin, asmbin_path, chat_script, 4, 1)
            turns_mt, _ = run_asm_chat_turns(asm_bin, asmbin_path, chat_script, 4, args.threads)
            print(f"  1T turns         : {turns_1t}")
            print(f"  {args.threads}T turns        : {turns_mt}")
            print(f"  Quant ref turns  : {[q_t1, q_t2, q_t3]}")

            assert len(turns_1t) == 3, f"Expected 3 chat turns, got {len(turns_1t)}"
            assert turns_1t == turns_mt, f"Multi-turn 1T vs {args.threads}T mismatch: {turns_1t} vs {turns_mt}"
            assert turns_1t[0] == q_t1, f"Turn 1 mismatch: {turns_1t[0]} vs {q_t1}"
            assert turns_1t[1] == q_t2, f"Turn 2 mismatch: {turns_1t[1]} vs {q_t2}"
            assert turns_1t[2] == turns_1t[0], f"/clear state reset failed: Turn 3 {turns_1t[2]} != Turn 1 {turns_1t[0]}"

            print("\nALL QWEN3-NEXT .ASMBIN V4 PARITY & STATE RESET CHECKS PASSED!")
        else:
            print(
                "\n[INFO] build/asm-llm not found in current OS environment.\n"
                "To run full assembly verification on Linux:\n"
                "  make AVX1=1 inference os\n"
                "  python3 scripts/verify_qwen3_next_ref.py --asm-bin build/asm-llm\n"
            )


if __name__ == "__main__":
    main()
