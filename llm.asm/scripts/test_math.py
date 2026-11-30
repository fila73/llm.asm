#!/usr/bin/env python3
"""Unit-test pure x86-64 assembly math & Q8_0 matmul kernels against Python/NumPy."""

import math
import subprocess
import sys
import numpy as np


def main():
    bin_cmd = sys.argv[1:] if len(sys.argv) > 1 else ["build/test_math"]
    rng = np.random.default_rng(12345)

    # 1. expf inputs: cover [-100, +20] including edge cases, negatives, zeros, large neg
    in_exp = np.concatenate([
        np.array([-120.0, -88.0, -87.0, -50.0, -10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 80.0], dtype=np.float32),
        rng.uniform(-20.0, 15.0, size=48).astype(np.float32),
    ])

    # 2. sincosf inputs: cover [-5000, +5000] including RoPE-scale large angles
    in_sc = np.concatenate([
        np.array([-4096.0, -1000.0, -math.pi, -math.pi/2, -1.0, -0.1, 0.0, 0.1, 1.0, math.pi/2, math.pi, 10.0, 100.0, 1000.0, 4096.0, 12345.67], dtype=np.float32),
        rng.uniform(-500.0, 500.0, size=48).astype(np.float32),
    ])

    # 3. rmsnorm (n=128)
    in_rms_x = rng.normal(0.0, 2.0, size=128).astype(np.float32)
    in_rms_w = rng.normal(1.0, 0.3, size=128).astype(np.float32)

    # 4. silu_mul (n=64), including huge negative & positive gate values!
    in_gate = np.concatenate([
        np.array([-150.0, -90.0, -20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0, 90.0, 150.0, -0.001, 0.001, -50.0, 50.0, -100.0], dtype=np.float32),
        rng.normal(0.0, 5.0, size=48).astype(np.float32),
    ])
    in_up = rng.normal(0.0, 2.0, size=64).astype(np.float32)

    # 5. matmul Q8_0 (8 rows x 64 cols): v1 fp32 scales + v2 fp16 scales
    in_mm_x = rng.normal(0.0, 1.5, size=64).astype(np.float32)
    w_f32 = rng.normal(0.0, 0.5, size=(8, 64)).astype(np.float32)
    wb = w_f32.reshape(8, 2, 32)
    ws = (np.max(np.abs(wb), axis=2) / np.float32(127.0)).astype(np.float32)
    wq = np.clip(np.rint(wb / ws[:, :, None]), -127, 127).astype(np.int8)
    in_mm_w = np.concatenate([wq.reshape(8, 64).view(np.uint8), ws.astype("<f4").view(np.uint8).reshape(8, 8)], axis=1).tobytes()

    ws16 = ws.astype(np.float16)
    ws16_f32 = ws16.astype(np.float32)
    wq16 = np.clip(np.rint(wb / ws16_f32[:, :, None]), -127, 127).astype(np.int8)
    in_mm_w16 = np.concatenate([wq16.reshape(8, 64).view(np.uint8), ws16.astype("<f2").view(np.uint8).reshape(8, 4)], axis=1).tobytes()

    # 6. matmul Q4_0 (7 rows x 128 cols) + dequant_row_q4_0 (row 0, K=128)
    in_q4_x = rng.normal(0.0, 1.5, size=128).astype(np.float32)
    w4_f32 = rng.normal(0.0, 0.5, size=(7, 128)).astype(np.float32)
    w4b = w4_f32.reshape(7, 4, 32)
    w4s16 = (np.max(np.abs(w4b), axis=2) / np.float32(7.0)).astype(np.float16)
    w4s_f32 = w4s16.astype(np.float32)
    w4q = np.clip(np.rint(w4b / w4s_f32[:, :, None]), -8, 7).astype(np.int32)
    w4u = (w4q + 8).astype(np.uint8)
    w4_packed = (w4u[:, :, :16] | (w4u[:, :, 16:] << 4)).reshape(7, 64)
    in_q4_w = np.concatenate([w4_packed, w4s16.astype("<f2").view(np.uint8).reshape(7, 8)], axis=1).tobytes()

    # 7. dot_f32_f16_avx2 (n=128)
    in_kv_q = rng.normal(0.0, 1.5, size=128).astype(np.float32)
    in_kv_k = rng.normal(0.0, 1.5, size=128).astype(np.float16)

    # 8. saxpy_f32_f16_avx2 (n=128)
    in_sax_dst = rng.normal(0.0, 1.5, size=128).astype(np.float32)
    in_sax_v = rng.normal(0.0, 1.5, size=128).astype(np.float16)
    in_sax_alpha = np.array([0.375], dtype=np.float32)

    # 9. matmul_f32_range (M=7, K=128)
    in_f32_w = rng.normal(0.0, 0.5, size=(7, 128)).astype(np.float32)
    in_f32_x = rng.normal(0.0, 1.5, size=128).astype(np.float32)

    # 10. moe_topk_select (n_experts=16, top_k=4, includes deliberate tie to test lowest-index tie-break)
    in_moe_probs = rng.uniform(0.01, 0.9, size=16).astype(np.float32)
    in_moe_probs[2] = np.float32(0.85)
    in_moe_probs[9] = np.float32(0.85)

    payload = (
        in_exp.tobytes()
        + in_sc.tobytes()
        + in_rms_x.tobytes()
        + in_rms_w.tobytes()
        + in_gate.tobytes()
        + in_up.tobytes()
        + in_mm_x.tobytes()
        + in_mm_w
        + in_mm_w16
        + in_q4_x.tobytes()
        + in_q4_w
        + in_kv_q.tobytes()
        + in_kv_k.astype("<f2").tobytes()
        + in_sax_dst.tobytes()
        + in_sax_v.astype("<f2").tobytes()
        + in_sax_alpha.tobytes()
        + in_f32_w.tobytes()
        + in_f32_x.tobytes()
        + in_moe_probs.tobytes()
    )

    proc = subprocess.run(bin_cmd, input=payload, capture_output=True, check=True)
    raw = proc.stdout

    off = 0
    def take(dtype, count):
        nonlocal off
        dt = np.dtype(dtype)
        arr = np.frombuffer(raw, dtype=dt, count=count, offset=off)
        off += count * dt.itemsize
        return arr

    out_exp = take("<f4", 64)
    out_sin = take("<f4", 64)
    out_cos = take("<f4", 64)
    out_rope = take("<f8", 64)
    out_rms = take("<f4", 128)
    out_silu = take("<f4", 64)
    out_mm = take("<f4", 8)
    out_mm16 = take("<f4", 8)
    out_q4 = take("<f4", 7)
    out_dq_q4 = take("<f4", 128)
    out_dot_f16 = take("<f4", 1)
    out_sax_dst = take("<f4", 128)
    out_f32_mm = take("<f4", 7)
    out_topk_ids0 = take("<u4", 4)
    out_topk_w0 = take("<f4", 4)
    out_topk_ids1 = take("<u4", 4)
    out_topk_w1 = take("<f4", 4)
    assert off == len(raw), f"Extra output bytes: {len(raw) - off}"

    # References
    ref_exp = np.array([0.0 if x < -87.33654 else math.exp(float(x)) for x in in_exp], dtype=np.float64)
    rel_exp = np.max(np.abs(out_exp.astype(np.float64) - ref_exp) / np.maximum(ref_exp, 1e-30))

    ref_sin = np.array([math.sin(float(x)) for x in in_sc], dtype=np.float64)
    ref_cos = np.array([math.cos(float(x)) for x in in_sc], dtype=np.float64)
    err_sin = np.max(np.abs(out_sin.astype(np.float64) - ref_sin))
    err_cos = np.max(np.abs(out_cos.astype(np.float64) - ref_cos))

    ref_rope = 1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0))
    err_rope = np.max(np.abs(out_rope - ref_rope))

    ss = np.mean(in_rms_x.astype(np.float64) ** 2)
    ref_rms = (in_rms_x.astype(np.float64) / math.sqrt(ss + 1e-6)) * in_rms_w.astype(np.float64)
    err_rms = np.max(np.abs(out_rms.astype(np.float64) - ref_rms))

    ref_silu = np.array([
        (float(g) / (1.0 + math.exp(-float(g))) if g >= 0 else float(g) * math.exp(float(g)) / (1.0 + math.exp(float(g)))) * float(u)
        for g, u in zip(in_gate, in_up)
    ], dtype=np.float64)
    rel_silu = np.max(np.abs(out_silu.astype(np.float64) - ref_silu) / np.maximum(np.abs(ref_silu), 1.0))

    xb = in_mm_x.reshape(2, 32).astype(np.float32)
    ref_mm_f32 = np.sum(np.einsum("mnb,nb->mn", wq.astype(np.float32), xb) * ws, axis=1).astype(np.float32)
    ref_mm16_f32 = np.sum(np.einsum("mnb,nb->mn", wq16.astype(np.float32), xb) * ws16_f32, axis=1).astype(np.float32)

    # Exact Q8_0 x Q8_0 reference for FAST_Q8=1 builds
    x_amax = np.max(np.abs(xb), axis=1)
    xs = (x_amax * np.float32(1.0 / 127.0)).astype(np.float32)
    x_inv = np.where(x_amax > 0.0, np.float32(127.0) / x_amax, np.float32(0.0)).astype(np.float32)
    xq = np.clip(np.rint(xb * x_inv[:, None]), -127, 127).astype(np.int8)
    ref_mm_q8 = np.sum(np.einsum("mnb,nb->mn", wq.astype(np.int32), xq.astype(np.int32)).astype(np.float32) * (ws * xs[None, :]), axis=1).astype(np.float32)
    ref_mm16_q8 = np.sum(np.einsum("mnb,nb->mn", wq16.astype(np.int32), xq.astype(np.int32)).astype(np.float32) * (ws16_f32 * xs[None, :]), axis=1).astype(np.float32)

    err_mm_f32 = float(np.max(np.abs(out_mm - ref_mm_f32)))
    err_mm_q8 = float(np.max(np.abs(out_mm - ref_mm_q8)))
    err_mm16_f32 = float(np.max(np.abs(out_mm16 - ref_mm16_f32)))
    err_mm16_q8 = float(np.max(np.abs(out_mm16 - ref_mm16_q8)))

    fast_mode = err_mm_q8 < err_mm_f32
    mode_str = "FAST_Q8=1 (Q8_0xQ8_0)" if fast_mode else "FAST_Q8=0 (Q8_0xFP32)"
    err_mm = err_mm_q8 if fast_mode else err_mm_f32
    err_mm16 = err_mm16_q8 if fast_mode else err_mm16_f32

    # 6. Q4_0 dequant + matmul references
    ref_dq_q4 = (w4q[0] * w4s_f32[0, :, None]).reshape(128).astype(np.float32)
    err_dq_q4 = float(np.max(np.abs(out_dq_q4 - ref_dq_q4)))

    x4b = in_q4_x.reshape(4, 32).astype(np.float32)
    ref_q4_f32 = np.sum(np.einsum("mnb,nb->mn", w4q.astype(np.float32), x4b) * w4s_f32, axis=1).astype(np.float32)
    x4_amax = np.max(np.abs(x4b), axis=1)
    x4s = (x4_amax * np.float32(1.0 / 127.0)).astype(np.float32)
    x4_inv = np.where(x4_amax > 0.0, np.float32(127.0) / x4_amax, np.float32(0.0)).astype(np.float32)
    x4q = np.clip(np.rint(x4b * x4_inv[:, None]), -127, 127).astype(np.int32)
    ref_q4_q8 = np.sum(np.einsum("mnb,nb->mn", w4q.astype(np.int32), x4q).astype(np.float32) * (w4s_f32 * x4s[None, :]), axis=1).astype(np.float32)
    err_q4 = float(np.max(np.abs(out_q4 - (ref_q4_q8 if fast_mode else ref_q4_f32))))
    err_q4_vs_f32 = float(np.max(np.abs(out_q4 - ref_q4_f32)))

    # 7. dot_f32_f16_avx2 reference
    ref_dot_f16 = float(np.dot(in_kv_q.astype(np.float64), in_kv_k.astype(np.float32).astype(np.float64)))
    err_dot_f16 = abs(float(out_dot_f16[0]) - ref_dot_f16)

    # 8. saxpy_f32_f16_avx2 reference
    ref_sax_dst = (in_sax_dst.astype(np.float64) + float(in_sax_alpha[0]) * in_sax_v.astype(np.float32).astype(np.float64)).astype(np.float32)
    err_sax_f16 = float(np.max(np.abs(out_sax_dst - ref_sax_dst)))

    # 9. matmul_f32_range reference
    ref_f32_mm = (in_f32_w.astype(np.float64) @ in_f32_x.astype(np.float64)).astype(np.float32)
    err_f32_mm = float(np.max(np.abs(out_f32_mm - ref_f32_mm)))

    # 10. moe_topk_select reference (descending, lowest index wins ties)
    order = sorted(range(16), key=lambda i: (-float(in_moe_probs[i]), i))[:4]
    ref_ids = np.array(order, dtype=np.uint32)
    ref_w0 = in_moe_probs[ref_ids].astype(np.float32)
    ref_w1 = (ref_w0 / np.sum(ref_w0, dtype=np.float32)).astype(np.float32)
    err_topk_w0 = float(np.max(np.abs(out_topk_w0 - ref_w0)))
    err_topk_w1 = float(np.max(np.abs(out_topk_w1 - ref_w1)))

    print(f"Detected matmul mode: {mode_str}")
    print(f"fast_expf_avx2   max_rel_err = {rel_exp:.3e}  (target < 1e-6)")
    print(f"fast_sincosf sin max_abs_err = {err_sin:.3e}  (target < 1e-6)")
    print(f"fast_sincosf cos max_abs_err = {err_cos:.3e}  (target < 1e-6)")
    print(f"init_rope_freqs  max_abs_err = {err_rope:.3e}  (target < 1e-12)")
    print(f"rmsnorm_avx2     max_abs_err = {err_rms:.3e}  (target < 1e-6)")
    print(f"silu_mul_avx2    max_rel_err = {rel_silu:.3e}  (target < 1e-6)")
    print(f"matmul_q8_0 v1   max_abs_err = {err_mm:.3e}  (target < 1e-5, vs FP32={err_mm_f32:.3e})")
    print(f"matmul_q8_0 v2   max_abs_err = {err_mm16:.3e}  (target < 1e-5, vs FP32={err_mm16_f32:.3e})")
    print(f"dequant_row_q4_0 max_abs_err = {err_dq_q4:.3e}  (target < 1e-6)")
    print(f"matmul_q4_0      max_abs_err = {err_q4:.3e}  (target < 1e-5, vs FP32={err_q4_vs_f32:.3e})")
    print(f"dot_f32_f16_avx2 max_abs_err = {err_dot_f16:.3e}  (target < 1e-4)")
    print(f"saxpy_f32_f16    max_abs_err = {err_sax_f16:.3e}  (target < 1e-5)")
    print(f"matmul_f32_range max_abs_err = {err_f32_mm:.3e}  (target < 1e-4)")
    print(f"moe_topk_select  ids0={out_topk_ids0.tolist()} ids1={out_topk_ids1.tolist()} err_w0={err_topk_w0:.3e} err_w1={err_topk_w1:.3e}")

    assert rel_exp < 1e-6, f"expf error too high: {rel_exp}"
    assert err_sin < 1e-6, f"sinf error too high: {err_sin}"
    assert err_cos < 1e-6, f"cosf error too high: {err_cos}"
    assert err_rope < 1e-12, f"rope freq error too high: {err_rope}"
    assert err_rms < 1e-6, f"rmsnorm error too high: {err_rms}"
    assert rel_silu < 1e-6, f"silu error too high: {rel_silu}"
    assert err_mm < 1e-5, f"matmul v1 error too high: {err_mm}"
    assert err_mm16 < 1e-5, f"matmul v2 error too high: {err_mm16}"
    assert err_dq_q4 < 1e-6, f"dequant_row_q4_0 error too high: {err_dq_q4}"
    assert err_q4 < 1e-5, f"matmul_q4_0 error too high: {err_q4}"
    assert err_dot_f16 < 1e-4, f"dot_f32_f16 error too high: {err_dot_f16}"
    assert err_sax_f16 < 1e-5, f"saxpy_f32_f16 error too high: {err_sax_f16}"
    assert err_f32_mm < 1e-4, f"matmul_f32_range error too high: {err_f32_mm}"
    assert np.array_equal(out_topk_ids0, ref_ids), f"topk ids0 mismatch: {out_topk_ids0} vs {ref_ids}"
    assert np.array_equal(out_topk_ids1, ref_ids), f"topk ids1 mismatch: {out_topk_ids1} vs {ref_ids}"
    assert err_topk_w0 < 1e-6, f"topk w0 error too high: {err_topk_w0}"
    assert err_topk_w1 < 1e-6, f"topk w1 error too high: {err_topk_w1}"
    print("\nALL PURE-ASM MATH & SIMD KERNEL UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
