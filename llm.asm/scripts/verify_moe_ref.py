#!/usr/bin/env python3
"""
Milestone 3 synthetic end-to-end verification for .asmbin v3 (MoE + Q4_0 + untied lm_head + FP16 KV-cache).

1. Generates a synthetic Qwen3MoeForCausalLM model in a temp directory as valid BF16 safetensors
   + config.json + minimal tokenizer.json.
2. Exports it with scripts/export_moe_q4.py (--quant q4_0 --lm-head-quant q8_0 --emb-quant q8_0 --kv-fp16).
3. Computes pure-NumPy reference logits & 8 greedy decode tokens on BOTH:
     - Unquantized BF16->FP32 weights
     - Quantized Q4_0/Q8_0 + FP16 KV-cache weights read from the exported .asmbin v3
4. If build/asm-llm (or --asm-bin) is available, runs 1T vs multi-thread bit-exactness checks
   and verifies prefill logit cosine similarity (> 0.99) and greedy token match.
"""

import argparse
import json
import math
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
FLAG_Q4_0 = 8
FLAG_NORM_TOPK_PROB = 16
FLAG_MOE = 32
FLAG_LM_HEAD_Q8 = 64
FLAG_EMB_Q8 = 128
FLAG_KV_FP16 = 256


def align64(n: int) -> int:
    return (n + 63) & ~63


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


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    bf16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return bf16.tobytes()


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def write_synthetic_moe_model(model_dir: str, seed: int = 12345):
    rng = np.random.default_rng(seed)
    cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "intermediate_size": 512,
        "vocab_size": 512,
        "tie_word_embeddings": False,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 4096,
    }
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    b2u = bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    # Add 256 extra tokens up to vocab_size=512 plus simple byte merges
    merges = []
    for i in range(256):
        tok_str = b2u[(i * 7 + 65) % 256] + b2u[(i * 13 + 97) % 256]
        while tok_str in vocab:
            tok_str = tok_str + b2u[i % 256]
        vocab[tok_str] = 256 + i
    tok_json = {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
        "added_tokens": [],
    }
    with open(os.path.join(model_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tok_json, f)

    dim = cfg["hidden_size"]
    hid = cfg["moe_intermediate_size"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    n_experts = cfg["num_experts"]
    vocab_size = cfg["vocab_size"]

    tensors_f32 = {}

    def add_t(name: str, shape: tuple[int, ...], std: float, mean: float = 0.0):
        arr = rng.normal(mean, std, size=shape).astype(np.float32)
        # Round through BF16 so unquantized reference matches safetensors exactly
        raw = f32_to_bf16_bytes(arr)
        tensors_f32[name] = (bf16_bytes_to_f32(raw, shape), raw)

    add_t("model.embed_tokens.weight", (vocab_size, dim), 0.50)
    add_t("lm_head.weight", (vocab_size, dim), 0.10)
    add_t("model.norm.weight", (dim,), 0.05, mean=1.0)

    for l in range(n_layers):
        p = f"model.layers.{l}"
        add_t(f"{p}.input_layernorm.weight", (dim,), 0.05, mean=1.0)
        add_t(f"{p}.self_attn.q_norm.weight", (head_dim,), 0.05, mean=1.0)
        add_t(f"{p}.self_attn.k_norm.weight", (head_dim,), 0.05, mean=1.0)
        add_t(f"{p}.post_attention_layernorm.weight", (dim,), 0.05, mean=1.0)
        add_t(f"{p}.self_attn.q_proj.weight", (q_dim, dim), 0.04)
        add_t(f"{p}.self_attn.k_proj.weight", (kv_dim, dim), 0.04)
        add_t(f"{p}.self_attn.v_proj.weight", (kv_dim, dim), 0.04)
        add_t(f"{p}.self_attn.o_proj.weight", (dim, q_dim), 0.02)
        add_t(f"{p}.mlp.gate.weight", (n_experts, dim), 0.25)
        for e in range(n_experts):
            ep = f"{p}.mlp.experts.{e}"
            add_t(f"{ep}.gate_proj.weight", (hid, dim), 0.04)
            add_t(f"{ep}.up_proj.weight", (hid, dim), 0.04)
            add_t(f"{ep}.down_proj.weight", (dim, hid), 0.02)

    # Write valid safetensors file
    st_header = {}
    data_chunks = []
    offset = 0
    for name, (arr, raw) in tensors_f32.items():
        st_header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        data_chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(st_header).encode("utf-8")
    pad_len = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad_len

    st_path = os.path.join(model_dir, "model.safetensors")
    with open(st_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in data_chunks:
            f.write(chunk)

    weights_f32 = {k: v[0] for k, v in tensors_f32.items()}
    return cfg, weights_f32


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ss = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(ss + np.float32(eps))
    return (x * inv * w).astype(np.float32)


def softmax_f32(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp((x - m).astype(np.float32)).astype(np.float32)
    return (e / np.sum(e, dtype=np.float32)).astype(np.float32)


def silu_mul(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    ax = np.abs(gate)
    e = np.exp(-ax).astype(np.float32)
    num = np.where(gate < 0, e, np.float32(1.0))
    silu = (gate * num) / (np.float32(1.0) + e)
    return (silu * up).astype(np.float32)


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


def load_asmbin_v3_dequant(path: str):
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            buf = memoryview(mm)
            hdr = struct.unpack_from("<4sIIIIIIIIIffIIIIQQQQQQQII", buf, 0)
            assert hdr[0] == b"ASML" and hdr[1] == 3
            (
                _,
                _,
                dim,
                hidden_dim,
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
                off_layers,
                layer_stride,
                off_final_norm,
                _,
                off_lm_head,
                n_experts,
                top_k,
            ) = hdr

            is_q4 = bool(flags & FLAG_Q4_0)
            emb_q8 = bool(flags & FLAG_EMB_Q8) or not is_q4
            lmh_q8 = bool(flags & FLAG_LM_HEAD_Q8) or not is_q4
            kv_fp16 = bool(flags & FLAG_KV_FP16)
            norm_topk = bool(flags & FLAG_NORM_TOPK_PROB)

            q_dim = n_heads * head_dim
            kv_dim = n_kv_heads * head_dim

            def row_stride(cols):
                return ((cols >> 1) + (cols >> 4)) if is_q4 else (cols + (cols >> 4))

            dequant_w = dequant_q4_0_matrix if is_q4 else dequant_q8_0_matrix

            weights = {}
            weights["model.embed_tokens.weight"] = (
                dequant_q8_0_matrix if emb_q8 else dequant_q4_0_matrix
            )(buf, off_embed, vocab_size, dim)
            if flags & FLAG_TIED_EMB:
                weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
            else:
                weights["lm_head.weight"] = (
                    dequant_q8_0_matrix if lmh_q8 else dequant_q4_0_matrix
                )(buf, off_lm_head, vocab_size, dim)
            weights["model.norm.weight"] = np.frombuffer(buf, dtype="<f4", count=dim, offset=off_final_norm).copy()

            dim_stride = row_stride(dim)
            qdim_stride = row_stride(q_dim)
            hid_stride = row_stride(hidden_dim)

            for l in range(n_layers):
                pos = off_layers + l * layer_stride
                p = f"model.layers.{l}"
                weights[f"{p}.input_layernorm.weight"] = np.frombuffer(buf, dtype="<f4", count=dim, offset=pos).copy()
                pos += dim * 4
                weights[f"{p}.self_attn.q_norm.weight"] = np.frombuffer(buf, dtype="<f4", count=head_dim, offset=pos).copy()
                pos += head_dim * 4
                weights[f"{p}.self_attn.k_norm.weight"] = np.frombuffer(buf, dtype="<f4", count=head_dim, offset=pos).copy()
                pos += head_dim * 4
                weights[f"{p}.post_attention_layernorm.weight"] = np.frombuffer(buf, dtype="<f4", count=dim, offset=pos).copy()
                pos += dim * 4

                pos = align64(pos)
                weights[f"{p}.self_attn.q_proj.weight"] = dequant_w(buf, pos, q_dim, dim)
                pos += q_dim * dim_stride
                weights[f"{p}.self_attn.k_proj.weight"] = dequant_w(buf, pos, kv_dim, dim)
                pos += kv_dim * dim_stride
                weights[f"{p}.self_attn.v_proj.weight"] = dequant_w(buf, pos, kv_dim, dim)
                pos += kv_dim * dim_stride

                pos = align64(pos)
                weights[f"{p}.self_attn.o_proj.weight"] = dequant_w(buf, pos, dim, q_dim)
                pos += dim * qdim_stride

                pos = align64(pos)
                weights[f"{p}.mlp.gate.weight"] = np.frombuffer(
                    buf, dtype="<f4", count=n_experts * dim, offset=pos
                ).reshape(n_experts, dim).copy()
                pos += n_experts * dim * 4

                pos = align64(pos)
                exp_down_off = align64(2 * hidden_dim * dim_stride)
                exp_stride = align64(exp_down_off + dim * hid_stride)
                for e in range(n_experts):
                    ebase = pos + e * exp_stride
                    ep = f"{p}.mlp.experts.{e}"
                    weights[f"{ep}.gate_proj.weight"] = dequant_w(buf, ebase, hidden_dim, dim)
                    weights[f"{ep}.up_proj.weight"] = dequant_w(buf, ebase + hidden_dim * dim_stride, hidden_dim, dim)
                    weights[f"{ep}.down_proj.weight"] = dequant_w(buf, ebase + exp_down_off, dim, hidden_dim)

            cfg = {
                "hidden_size": dim,
                "moe_intermediate_size": hidden_dim,
                "num_hidden_layers": n_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab_size,
                "rms_norm_eps": rms_eps,
                "rope_theta": rope_theta,
                "num_experts": n_experts,
                "num_experts_per_tok": top_k,
                "norm_topk_prob": norm_topk,
                "eos_1": eos_1,
                "eos_2": eos_2,
                "kv_fp16": kv_fp16,
            }
            buf.release()
            return cfg, weights
        finally:
            mm.close()


def forward_moe_ref(cfg: dict, weights: dict, prompt_ids: list[int], n_gen: int, kv_fp16: bool):
    dim = cfg["hidden_size"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    n_experts = cfg["num_experts"]
    top_k = cfg["num_experts_per_tok"]
    norm_topk = cfg["norm_topk_prob"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    gqa_group = n_heads // n_kv_heads
    half = head_dim // 2
    scale = np.float32(1.0 / math.sqrt(head_dim))

    max_len = len(prompt_ids) + n_gen + 4
    k_cache = np.zeros((n_layers, max_len, n_kv_heads, head_dim), dtype=np.float16 if kv_fp16 else np.float32)
    v_cache = np.zeros((n_layers, max_len, n_kv_heads, head_dim), dtype=np.float16 if kv_fp16 else np.float32)

    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))

    def step(tok_id: int, pos: int, compute_logits: bool):
        x = weights["model.embed_tokens.weight"][tok_id].astype(np.float32, copy=True)
        angles = pos * inv_freq
        cos_v = np.cos(angles).astype(np.float32)[None, :]
        sin_v = np.sin(angles).astype(np.float32)[None, :]

        for l in range(n_layers):
            p = f"model.layers.{l}"
            h = rmsnorm(x, weights[f"{p}.input_layernorm.weight"], eps)
            q = (weights[f"{p}.self_attn.q_proj.weight"] @ h).reshape(n_heads, head_dim)
            k = (weights[f"{p}.self_attn.k_proj.weight"] @ h).reshape(n_kv_heads, head_dim)
            v = (weights[f"{p}.self_attn.v_proj.weight"] @ h).reshape(n_kv_heads, head_dim)

            q = rmsnorm(q, weights[f"{p}.self_attn.q_norm.weight"], eps)
            k = rmsnorm(k, weights[f"{p}.self_attn.k_norm.weight"], eps)

            q1, q2 = q[:, :half], q[:, half:]
            q = np.concatenate([q1 * cos_v - q2 * sin_v, q2 * cos_v + q1 * sin_v], axis=-1)
            k1, k2 = k[:, :half], k[:, half:]
            k = np.concatenate([k1 * cos_v - k2 * sin_v, k2 * cos_v + k1 * sin_v], axis=-1)

            if kv_fp16:
                k_cache[l, pos] = k.astype(np.float16)
                v_cache[l, pos] = v.astype(np.float16)
            else:
                k_cache[l, pos] = k
                v_cache[l, pos] = v

            att_out = np.zeros((n_heads, head_dim), dtype=np.float32)
            for head in range(n_heads):
                kv_h = head // gqa_group
                k_past = k_cache[l, : pos + 1, kv_h].astype(np.float32)
                v_past = v_cache[l, : pos + 1, kv_h].astype(np.float32)
                scores = (k_past @ q[head]) * scale
                probs = softmax_f32(scores)
                att_out[head] = probs @ v_past

            x = x + (weights[f"{p}.self_attn.o_proj.weight"] @ att_out.reshape(-1))

            # MoE MLP
            h2 = rmsnorm(x, weights[f"{p}.post_attention_layernorm.weight"], eps)
            router_logits = weights[f"{p}.mlp.gate.weight"] @ h2
            router_probs = softmax_f32(router_logits)

            # Top-K matching moe_topk_select tie-break (lowest index wins)
            order = np.argsort(-router_probs, kind="stable")
            topk_ids = order[:top_k]
            topk_w = router_probs[topk_ids].astype(np.float32)
            if norm_topk and np.sum(topk_w) > 0:
                topk_w = topk_w / np.sum(topk_w, dtype=np.float32)

            moe_out = np.zeros(dim, dtype=np.float32)
            for j in range(top_k):
                eid = int(topk_ids[j])
                ep = f"{p}.mlp.experts.{eid}"
                gate = weights[f"{ep}.gate_proj.weight"] @ h2
                up = weights[f"{ep}.up_proj.weight"] @ h2
                act = silu_mul(gate, up)
                exp_out = weights[f"{ep}.down_proj.weight"] @ act
                moe_out = moe_out + topk_w[j] * exp_out

            x = x + moe_out

        if not compute_logits:
            return None
        x = rmsnorm(x, weights["model.norm.weight"], eps)
        return (weights["lm_head.weight"] @ x).astype(np.float32)

    prefill_logits = None
    for pos, tid in enumerate(prompt_ids):
        is_last = pos == len(prompt_ids) - 1
        lg = step(tid, pos, is_last)
        if is_last:
            prefill_logits = lg

    gen = []
    next_tok = int(np.argmax(prefill_logits))
    for s in range(n_gen):
        gen.append(next_tok)
        if s == n_gen - 1:
            break
        lg = step(next_tok, len(prompt_ids) + s, True)
        next_tok = int(np.argmax(lg))
    return prefill_logits, gen


def metrics(a: np.ndarray, b: np.ndarray):
    diff = np.abs(a - b)
    cos = float(
        np.dot(a.astype(np.float64), b.astype(np.float64))
        / (np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64)))
    )
    return float(np.max(diff)), float(np.mean(diff)), cos


def run_asm(asm_bin: str, asmbin_path: str, tokens_csv: str, n_gen: int, threads: int):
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


def main():
    ap = argparse.ArgumentParser(description="Verify MoE + Q4_0 + FP16 KV-cache end-to-end")
    ap.add_argument("--asm-bin", default=None, help="Path to build/asm-llm (auto-detected if omitted)")
    ap.add_argument("--threads", type=int, default=8, help="Multi-thread count to compare against 1T")
    ap.add_argument("--n-gen", type=int, default=8)
    args = ap.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    exporter = os.path.join(script_dir, "export_moe_q4.py")

    asm_bin = args.asm_bin
    if asm_bin is None:
        cand = os.path.join(repo_root, "build", "asm-llm")
        if os.path.exists(cand) and os.name != "nt":
            asm_bin = cand

    prompt_ids = [10, 42, 105, 7, 200, 33]
    tokens_csv = ",".join(str(t) for t in prompt_ids)

    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"Generating synthetic Qwen3MoeForCausalLM in {tmpdir}...")
        fp32_cfg, fp32_weights = write_synthetic_moe_model(tmpdir)
        asmbin_path = os.path.join(tmpdir, "test_moe.asmbin")

        cmd_exp = [
            sys.executable,
            exporter,
            "--model-dir",
            tmpdir,
            "--output",
            asmbin_path,
            "--quant",
            "q4_0",
            "--lm-head-quant",
            "q8_0",
            "--emb-quant",
            "q8_0",
            "--kv-fp16",
        ]
        subprocess.run(cmd_exp, check=True)

        q_cfg, q_weights = load_asmbin_v3_dequant(asmbin_path)

        print("Running unquantized BF16->FP32 NumPy reference...")
        fp32_logits, fp32_gen = forward_moe_ref(fp32_cfg, fp32_weights, prompt_ids, args.n_gen, kv_fp16=False)

        print("Running quantized Q4_0/Q8_0 + FP16 KV NumPy reference...")
        q_logits, q_gen = forward_moe_ref(q_cfg, q_weights, prompt_ids, args.n_gen, kv_fp16=True)

        max_d, mean_d, cos_q_fp32 = metrics(q_logits, fp32_logits)
        print(f"\n[Quantized Q4_0+FP16KV Ref vs Unquantized FP32 Ref]")
        print(f"  cosine_similarity: {cos_q_fp32:.7f} (max_abs={max_d:.5f}, mean_abs={mean_d:.5f})")
        print(f"  FP32 gen         : {fp32_gen}")
        print(f"  Q4_0+FP16KV gen  : {q_gen}")

        if asm_bin and os.path.exists(asm_bin):
            print(f"\nRunning {asm_bin} (1T vs {args.threads}T)...")
            asm_1t_logits, asm_1t_gen, _ = run_asm(asm_bin, asmbin_path, tokens_csv, args.n_gen, 1)
            asm_mt_logits, asm_mt_gen, _ = run_asm(asm_bin, asmbin_path, tokens_csv, args.n_gen, args.threads)

            mt_max, _, mt_cos = metrics(asm_1t_logits, asm_mt_logits)
            print(f"[1T vs {args.threads}T bit-exactness]")
            print(f"  max_abs_diff     : {mt_max:.9f} (cos={mt_cos:.9f})")
            print(f"  1T gen           : {asm_1t_gen}")
            print(f"  {args.threads}T gen           : {asm_mt_gen}")

            q_max, q_mean, q_cos = metrics(asm_1t_logits, q_logits)
            f_max, f_mean, f_cos = metrics(asm_1t_logits, fp32_logits)
            print(f"\n[asm-llm vs Quantized Q4_0+FP16KV Ref]")
            print(f"  cosine_similarity: {q_cos:.7f} (max_abs={q_max:.5f}, mean_abs={q_mean:.5f})")
            print(f"  greedy_match     : {asm_1t_gen == q_gen} ({sum(a==b for a,b in zip(asm_1t_gen, q_gen))}/{len(q_gen)})")

            print(f"\n[asm-llm vs Unquantized FP32 Ref]")
            print(f"  cosine_similarity: {f_cos:.7f} (max_abs={f_max:.5f}, mean_abs={f_mean:.5f})")
            print(f"  top1_match       : {int(np.argmax(asm_1t_logits)) == int(np.argmax(fp32_logits))}")
            print(f"  greedy_match     : {asm_1t_gen == fp32_gen} ({sum(a==b for a,b in zip(asm_1t_gen, fp32_gen))}/{len(fp32_gen)})")

            assert mt_max == 0.0, f"1T vs {args.threads}T logits differ: max_abs={mt_max}"
            assert asm_1t_gen == asm_mt_gen, f"1T vs {args.threads}T tokens differ: {asm_1t_gen} vs {asm_mt_gen}"
            assert cos_q_fp32 > 0.99, f"Quantized vs FP32 cosine {cos_q_fp32} <= 0.99"
            assert q_cos > 0.99, f"asm-llm vs Q4_0 ref cosine {q_cos} <= 0.99"
            assert f_cos > 0.99, f"asm-llm vs FP32 ref cosine {f_cos} <= 0.99"
            assert int(np.argmax(asm_1t_logits)) == int(np.argmax(fp32_logits)), "Prefill greedy token mismatch vs FP32!"
            assert asm_1t_gen == q_gen, f"Greedy sequence mismatch vs Q4_0 ref: asm={asm_1t_gen} vs q_ref={q_gen}"
            print("\nALL MILESTONE 3 CHECKS PASSED!")
        else:
            assert cos_q_fp32 > 0.99, f"Quantized vs FP32 cosine {cos_q_fp32} <= 0.99"
            assert q_gen[0] == fp32_gen[0], f"Prefill top1 mismatch: {q_gen[0]} vs {fp32_gen[0]}"
            print(
                "\n[INFO] build/asm-llm not found in current OS environment.\n"
                "To run full assembly verification in WSL/Linux:\n"
                "  make NASM=nasm.exe AVX1=1 inference os\n"
                "  python3 scripts/verify_moe_ref.py --asm-bin build/asm-llm\n"
            )


if __name__ == "__main__":
    main()
