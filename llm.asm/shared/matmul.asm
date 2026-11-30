; ============================================================================
; matmul.asm — High-throughput AVX2 + FMA + F16C Q8_0 matmul kernels (zero libc)
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Compile-time modes:
;   FAST_Q8=1 (default): Q8_0 x Q8_0 INT8xINT8 AVX2 (vpabsb + vpsignb +
;                        vpmaddubsw + vpmaddwd + vcvtdq2ps + vfmadd231ps),
;                        1-row sequential 4-block (128B) unrolled with
;                        next-row software prefetch for max DRAM streaming BW.
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 AVX2+FMA exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dequant_row_q4_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q4_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   matmul_f32_range  : (const float *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
;   dot_f32_f16_avx2  : (const float *q, const uint16 *k_f16, uint64 n) -> xmm0
;   saxpy_f32_f16_avx2: (float *dst, const uint16 *v_f16, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef AVX1_ONLY
%define AVX1_ONLY 0
%endif

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define Q8_MAX_K 16384
%ifdef MODEL_MAX_K
%if MODEL_MAX_K != Q8_MAX_K
%error MODEL_MAX_K (constants.inc) must equal Q8_MAX_K
%endif
%endif

section .text

global matmul_set_fp16
%if FAST_Q8
global quantize_x_q8_0
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global dequant_row_q4_0
global matmul_q4_0_range
global matmul_f32_range
global dot_f32_avx2
global saxpy_f32_avx2
global dot_f32_f16_avx2
global saxpy_f32_f16_avx2

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    vbroadcastss ymm4, [r8 + rax*4]     ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   r10d, word [r8 + rax*2]     ; v2 fp16 scale[b]
    vmovd   xmm4, r10d
    vcvtph2ps xmm4, xmm4
%if AVX1_ONLY
    vshufps xmm4, xmm4, xmm4, 0x00
%else
    vbroadcastss ymm4, xmm4
%endif
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

%if AVX1_ONLY
    vpmovsxbd xmm0, dword [rdi + r9]
    vpmovsxbd xmm1, dword [rdi + r9 + 4]
    vpmovsxbd xmm2, dword [rdi + r9 + 8]
    vpmovsxbd xmm3, dword [rdi + r9 + 12]
    vcvtdq2ps xmm0, xmm0
    vcvtdq2ps xmm1, xmm1
    vcvtdq2ps xmm2, xmm2
    vcvtdq2ps xmm3, xmm3
    vmulps  xmm0, xmm0, xmm4
    vmulps  xmm1, xmm1, xmm4
    vmulps  xmm2, xmm2, xmm4
    vmulps  xmm3, xmm3, xmm4
    vmovups [rsi + r10], xmm0
    vmovups [rsi + r10 + 16], xmm1
    vmovups [rsi + r10 + 32], xmm2
    vmovups [rsi + r10 + 48], xmm3

    vpmovsxbd xmm0, dword [rdi + r9 + 16]
    vpmovsxbd xmm1, dword [rdi + r9 + 20]
    vpmovsxbd xmm2, dword [rdi + r9 + 24]
    vpmovsxbd xmm3, dword [rdi + r9 + 28]
    vcvtdq2ps xmm0, xmm0
    vcvtdq2ps xmm1, xmm1
    vcvtdq2ps xmm2, xmm2
    vcvtdq2ps xmm3, xmm3
    vmulps  xmm0, xmm0, xmm4
    vmulps  xmm1, xmm1, xmm4
    vmulps  xmm2, xmm2, xmm4
    vmulps  xmm3, xmm3, xmm4
    vmovups [rsi + r10 + 64], xmm0
    vmovups [rsi + r10 + 80], xmm1
    vmovups [rsi + r10 + 96], xmm2
    vmovups [rsi + r10 + 112], xmm3
%else
    vpmovsxbd ymm0, qword [rdi + r9]
    vpmovsxbd ymm1, qword [rdi + r9 + 8]
    vpmovsxbd ymm2, qword [rdi + r9 + 16]
    vpmovsxbd ymm3, qword [rdi + r9 + 24]
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [rsi + r10], ymm0
    vmovups [rsi + r10 + 32], ymm1
    vmovups [rsi + r10 + 64], ymm2
    vmovups [rsi + r10 + 96], ymm3
%endif

    inc     rax
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]      : int8 in [-127, 127] (32-byte aligned, fits in L1D!)
;   q8_xs[0..K/32]     : float32 scale = max_abs / 127.0f
;   q8_xsum[0..K/32]   : int32 8 * sum(xq[b*32 .. b*32+31]) for Q4_0 offset
; ----------------------------------------------------------------------------
quantize_x_q8_0:
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32
    lea     r9, [rel q8_xq]
    lea     r10, [rel q8_xs]
    lea     r11, [rel q8_xsum]

%if AVX1_ONLY
    vbroadcastss ymm12, [rel q8_abs_mask]
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
    vmovdqa xmm10, [rel q8_min_i8_16]
    vmovdqa xmm11, [rel q8_ones_u8_16]
    vmovdqa xmm9,  [rel q8_one16_8]
%else
    vpbroadcastd ymm12, [rel q8_abs_mask]
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
    vmovdqa ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]
    vpbroadcastb ymm9,  [rel q8_one_u8]
    vpbroadcastw ymm8,  [rel q8_one16]
%endif

    xor     eax, eax                    ; b = 0
    xor     r8d, r8d                    ; x byte offset (b * 128)
    xor     edx, edx                    ; xq byte offset (b * 32)
.qlp:
    cmp     rax, rcx
    jae     .qdone

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5            ; xmm4 = max_abs

    vmulss  xmm5, xmm4, xmm13           ; scale_x = max_abs / 127.0f
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6            ; inv_scale = 0.0f if max_abs == 0
    vucomiss xmm4, xmm15
    jbe     .qinv_ok
    vdivss  xmm6, xmm14, xmm4           ; inv_scale = 127.0f / max_abs
.qinv_ok:
%if AVX1_ONLY
    vshufps xmm6, xmm6, xmm6, 0x00
    vinsertf128 ymm6, ymm6, xmm6, 1
%else
    vbroadcastss ymm6, xmm6
%endif

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

%if AVX1_ONLY
    vextractf128 xmm4, ymm0, 1
    vpackssdw xmm0, xmm0, xmm4          ; elements 0..7 (int16)
    vextractf128 xmm5, ymm1, 1
    vpackssdw xmm1, xmm1, xmm5          ; elements 8..15 (int16)
    vpacksswb xmm0, xmm0, xmm1          ; elements 0..15 (int8)
    vpmaxsb xmm0, xmm0, xmm10           ; clamp >= -127
    vmovdqa [r9 + rdx], xmm0            ; q8_xq[b*32 .. b*32+15]

    vextractf128 xmm4, ymm2, 1
    vpackssdw xmm2, xmm2, xmm4          ; elements 16..23 (int16)
    vextractf128 xmm5, ymm3, 1
    vpackssdw xmm3, xmm3, xmm5          ; elements 24..31 (int16)
    vpacksswb xmm2, xmm2, xmm3          ; elements 16..31 (int8)
    vpmaxsb xmm2, xmm2, xmm10           ; clamp >= -127
    vmovdqa [r9 + rdx + 16], xmm2       ; q8_xq[b*32+16 .. b*32+31]

    vpmaddubsw xmm0, xmm11, xmm0        ; sum pairs xq[0..15] -> 8x int16
    vpmaddubsw xmm2, xmm11, xmm2        ; sum pairs xq[16..31] -> 8x int16
    vpaddw     xmm0, xmm0, xmm2         ; 8x int16
    vpmaddwd   xmm0, xmm0, xmm9         ; 4x int32
    vphaddd    xmm0, xmm0, xmm0
    vphaddd    xmm0, xmm0, xmm0
    vmovd      esi, xmm0
    shl        esi, 3                   ; 8 * sum_x
    mov        [r11 + rax*4], esi
%else
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0           ; restore exact linear [0..31] byte order
    vpmaxsb ymm0, ymm0, ymm10           ; clamp >= -127 (prevents -128 overflow)

    vmovdqa [r9 + rdx], ymm0            ; q8_xq[b*32 .. b*32+31]

    vpmaddubsw ymm0, ymm9, ymm0         ; 16x int16
    vpmaddwd   ymm0, ymm0, ymm8         ; 8x int32
    vextracti128 xmm4, ymm0, 1
    vpaddd     xmm0, xmm0, xmm4         ; 4x int32
    vphaddd    xmm0, xmm0, xmm0
    vphaddd    xmm0, xmm0, xmm0
    vmovd      esi, xmm0
    shl        esi, 3                   ; 8 * sum_x
    mov        [r11 + rax*4], esi
%endif

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret

; Macro: 1-row x 4-block (128 bytes = 2 cache lines) INT8xINT8 AVX2 body.
; Preconditions:
;   rax = w (current row), r8 = s_cur = w + K (scales of current row)
;   r11 = q8_xq, rbx = byte offset into weights (multiple of 128)
;   ymm0..ymm3 = 4 independent f32 accumulators (hides FMA latency!)
;   ymm12 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3] duplicated in both 128b lanes
;   ymm15 = 16x int16(1)
; Prefetching [r8 + rbx] (= [w + K + rbx]) streams monotonically across both
; the current row's scales and the entire next row without jumping pages or
; resetting the CPU's L1/L2 hardware stream prefetcher.
%if AVX1_ONLY
%macro INT8_1BLK_AVX1 3
    vmovdqa    xmm4,  [r11 + rbx + (%1)]
    vmovdqa    xmm10, [r11 + rbx + (%1) + 16]
    vpabsb     xmm5,  xmm4
    vpabsb     xmm11, xmm10
    vmovdqu    xmm6,  [rax + rbx + (%1)]
    vmovdqu    xmm7,  [rax + rbx + (%1) + 16]
    vpsignb    xmm6,  xmm6, xmm4
    vpsignb    xmm7,  xmm7, xmm10
    vpmaddubsw xmm6,  xmm5, xmm6
    vpmaddubsw xmm7,  xmm11, xmm7
    vpmaddwd   xmm6,  xmm6, xmm15
    vpmaddwd   xmm7,  xmm7, xmm15
    vpaddd     xmm6,  xmm6, xmm7
    vcvtdq2ps  xmm6,  xmm6
    vpermilps  xmm8,  xmm12, (%2)
    vmulps     xmm6,  xmm6, xmm8
    vaddps     %3,    %3,   xmm6
%endmacro
%endif

%macro INT8_1ROW_4BLK 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]

%if AVX1_ONLY
    INT8_1BLK_AVX1  0, 0x00, xmm0
    INT8_1BLK_AVX1 32, 0x55, xmm1
    INT8_1BLK_AVX1 64, 0xAA, xmm2
    INT8_1BLK_AVX1 96, 0xFF, xmm3
%else
    ; Blocks 0 & 1 (+0, +32)
    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx]
    vmovdqu    ymm7,  [rax + rbx + 32]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0x00
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm0, ymm6, ymm8
    vfmadd231ps ymm1, ymm7, ymm9

    ; Blocks 2 & 3 (+64, +96)
    vmovdqa    ymm4,  [r11 + rbx + 64]
    vmovdqa    ymm10, [r11 + rbx + 96]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx + 64]
    vmovdqu    ymm7,  [rax + rbx + 96]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0xAA
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm2, ymm6, ymm8
    vfmadd231ps ymm3, ymm7, ymm9
%endif
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1: 1-row sequential 4-block (128B) unrolled AVX2 + FMA + F16C
; INT8xINT8 kernel with monotonic next-row software prefetch.
;   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
;   - 4 independent FP32 accumulators saturate Zen2/Haswell FMA & int pipes
;   - Zero stack accesses inside row/block loops
;   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; rdx = out_ptr = out + r0 * 4
%if AVX1_ONLY
    vmovdqa xmm15, [rel q8_one16_8]     ; 8x int16(1)
%else
    vpbroadcastw ymm15, [rel q8_one16]  ; 16x int16(1)
%endif
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f32:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp32)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      .tail_f32

align 16
.blk4_f32:
    vmovups    xmm12, [r8 + r9]         ; 4x fp32 scale_w
    vmulps     xmm12, xmm12, [rbp + r9] ; * 4x fp32 scale_x
%if !AVX1_ONLY
    vinsertf128 ymm12, ymm12, xmm12, 1
%endif

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      .blk4_f32

.tail_f32:
    cmp     rbx, r15
    jae     .red_f32
%if AVX1_ONLY
    vmovdqa    xmm4,  [r11 + rbx]
    vmovdqa    xmm10, [r11 + rbx + 16]
    vpabsb     xmm5,  xmm4
    vpabsb     xmm11, xmm10
    vmovdqu    xmm6,  [rax + rbx]
    vmovdqu    xmm7,  [rax + rbx + 16]
    vpsignb    xmm6,  xmm6, xmm4
    vpsignb    xmm7,  xmm7, xmm10
    vpmaddubsw xmm6,  xmm5, xmm6
    vpmaddubsw xmm7,  xmm11, xmm7
    vpmaddwd   xmm6,  xmm6, xmm15
    vpmaddwd   xmm7,  xmm7, xmm15
    vpaddd     xmm6,  xmm6, xmm7
    vcvtdq2ps  xmm6,  xmm6
    vmovss     xmm8,  [r8 + r9]
    vmulss     xmm8,  xmm8, [rbp + r9]
    vshufps    xmm8,  xmm8, xmm8, 0x00
    vmulps     xmm6,  xmm6, xmm8
    vaddps     xmm0,  xmm0, xmm6
%else
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmovss     xmm8, [r8 + r9]
    vmulss     xmm8, xmm8, [rbp + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
%endif
    add     rbx, 32
    add     r9, 4
    jmp     .tail_f32

.red_f32:
%if AVX1_ONLY
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f16:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp16)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      .tail_f16

align 16
.blk4_f16:
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    vcvtph2ps  xmm12, xmm12             ; -> 4x fp32
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
%if !AVX1_ONLY
    vinsertf128 ymm12, ymm12, xmm12, 1
%endif

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4_f16

.tail_f16:
    cmp     rbx, r15
    jae     .red_f16
%if AVX1_ONLY
    vmovdqa    xmm4,  [r11 + rbx]
    vmovdqa    xmm10, [r11 + rbx + 16]
    vpabsb     xmm5,  xmm4
    vpabsb     xmm11, xmm10
    vmovdqu    xmm6,  [rax + rbx]
    vmovdqu    xmm7,  [rax + rbx + 16]
    vpsignb    xmm6,  xmm6, xmm4
    vpsignb    xmm7,  xmm7, xmm10
    vpmaddubsw xmm6,  xmm5, xmm6
    vpmaddubsw xmm7,  xmm11, xmm7
    vpmaddwd   xmm6,  xmm6, xmm15
    vpmaddwd   xmm7,  xmm7, xmm15
    vpaddd     xmm6,  xmm6, xmm7
    vcvtdq2ps  xmm6,  xmm6
    movzx      ecx, word [r8 + r9]
    vmovd      xmm8, ecx
    vcvtph2ps  xmm8, xmm8
    vmulss     xmm8, xmm8, [rbp + r9*2]
    vshufps    xmm8, xmm8, xmm8, 0x00
    vmulps     xmm6, xmm6, xmm8
    vaddps     xmm0, xmm0, xmm6
%else
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    movzx      ecx, word [r8 + r9]
    vmovd      xmm8, ecx
    vcvtph2ps  xmm8, xmm8
    vmulss     xmm8, xmm8, [rbp + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
%endif
    add     rbx, 32
    add     r9, 2
    jmp     .tail_f16

.red_f16:
%if AVX1_ONLY
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f16

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%else
; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled AVX2 + FMA Q8_0 x FP32 matmul.
; Full FP32 activations (zero activation quantization noise).
; Auto-detects v1 FP32 scales vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = base_w_cur
    ; [rsp + 40] = is_fp16 (0 or 1)

    mov     rax, r9
    sub     rax, r8                     ; rows_left = r1 - r0
    jle     .exit
    mov     [rsp + 8], rax

    mov     ebp, [rel g_fp16_scales]
    mov     [rsp + 40], rbp

    ; row_stride = K + (K >> (is_fp16 ? 4 : 3))
    mov     rbx, rcx
    test    ebp, ebp
    jnz     .stride_f16
    shr     rbx, 3
    jmp     .stride_done
.stride_f16:
    shr     rbx, 4
.stride_done:
    add     rbx, rcx
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, r8
    imul    rax, rbx
    add     rdi, rax
    mov     [rsp + 32], rdi

    mov     r11, rsi                    ; x_ptr (float*)
    mov     r15, rcx                    ; K

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    lea     rdi, [rax + r15]            ; s0
    lea     r8,  [rcx + r15]            ; s1
    lea     r9,  [rdx + r15]            ; s2
    lea     r10, [rsi + r15]            ; s3

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    xor     r12d, r12d                  ; b_x = 0, 128, ...
    xor     r13d, r13d                  ; b_q = 0, 32,  ...
    xor     r14d, r14d                  ; b_idx = 0, 1, 2, ... (block index)
    mov     ebp, [rsp + 40]             ; is_fp16

%if AVX1_ONLY
%macro FP32_4ROW_4ELEM 2
    vpmovsxbd xmm12, dword [rax + r13 + (%1)]
    vpmovsxbd xmm13, dword [rcx + r13 + (%1)]
    vpmovsxbd xmm14, dword [rdx + r13 + (%1)]
    vpmovsxbd xmm15, dword [rsi + r13 + (%1)]
    vcvtdq2ps xmm12, xmm12
    vcvtdq2ps xmm13, xmm13
    vcvtdq2ps xmm14, xmm14
    vcvtdq2ps xmm15, xmm15
    vmulps    xmm12, xmm12, %2
    vmulps    xmm13, xmm13, %2
    vmulps    xmm14, xmm14, %2
    vmulps    xmm15, xmm15, %2
    vaddps    xmm8,  xmm8,  xmm12
    vaddps    xmm9,  xmm9,  xmm13
    vaddps    xmm10, xmm10, xmm14
    vaddps    xmm11, xmm11, xmm15
%endmacro
%endif

.blk4_lp:
%if AVX1_ONLY
    vmovups xmm4, [r11 + r12]
    vmovups xmm5, [r11 + r12 + 16]
    vmovups xmm6, [r11 + r12 + 32]
    vmovups xmm7, [r11 + r12 + 48]

    vpmovsxbd xmm8,  dword [rax + r13]
    vpmovsxbd xmm9,  dword [rcx + r13]
    vpmovsxbd xmm10, dword [rdx + r13]
    vpmovsxbd xmm11, dword [rsi + r13]
    vcvtdq2ps xmm8,  xmm8
    vcvtdq2ps xmm9,  xmm9
    vcvtdq2ps xmm10, xmm10
    vcvtdq2ps xmm11, xmm11
    vmulps    xmm8,  xmm8,  xmm4
    vmulps    xmm9,  xmm9,  xmm4
    vmulps    xmm10, xmm10, xmm4
    vmulps    xmm11, xmm11, xmm4

    FP32_4ROW_4ELEM  4, xmm5
    FP32_4ROW_4ELEM  8, xmm6
    FP32_4ROW_4ELEM 12, xmm7

    vmovups xmm4, [r11 + r12 + 64]
    vmovups xmm5, [r11 + r12 + 80]
    vmovups xmm6, [r11 + r12 + 96]
    vmovups xmm7, [r11 + r12 + 112]

    FP32_4ROW_4ELEM 16, xmm4
    FP32_4ROW_4ELEM 20, xmm5
    FP32_4ROW_4ELEM 24, xmm6
    FP32_4ROW_4ELEM 28, xmm7

    test    ebp, ebp
    jnz     .s0123_f16
    vmovss  xmm12, [rdi + r14*4]
    vmovss  xmm13, [r8  + r14*4]
    vmovss  xmm14, [r9  + r14*4]
    vmovss  xmm15, [r10 + r14*4]
    vshufps xmm12, xmm12, xmm12, 0x00
    vshufps xmm13, xmm13, xmm13, 0x00
    vshufps xmm14, xmm14, xmm14, 0x00
    vshufps xmm15, xmm15, xmm15, 0x00
    jmp     .s0123_ok
.s0123_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    vcvtph2ps xmm12, xmm12
    vshufps xmm12, xmm12, xmm12, 0x00
    movzx   ebx, word [r8  + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vshufps xmm13, xmm13, xmm13, 0x00
    movzx   ebx, word [r9  + r14*2]
    vmovd   xmm14, ebx
    vcvtph2ps xmm14, xmm14
    vshufps xmm14, xmm14, xmm14, 0x00
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm15, ebx
    vcvtph2ps xmm15, xmm15
    vshufps xmm15, xmm15, xmm15, 0x00
.s0123_ok:
    vmulps  xmm8,  xmm8,  xmm12
    vmulps  xmm9,  xmm9,  xmm13
    vmulps  xmm10, xmm10, xmm14
    vmulps  xmm11, xmm11, xmm15
    vaddps  xmm0,  xmm0,  xmm8
    vaddps  xmm1,  xmm1,  xmm9
    vaddps  xmm2,  xmm2,  xmm10
    vaddps  xmm3,  xmm3,  xmm11

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    vhaddps xmm0, xmm0, xmm1
    vhaddps xmm2, xmm2, xmm3
    vhaddps xmm0, xmm0, xmm2
%else
    vmovups ymm4, [r11 + r12]
    vmovups ymm5, [r11 + r12 + 32]
    vmovups ymm6, [r11 + r12 + 64]
    vmovups ymm7, [r11 + r12 + 96]

    ; --- Interleaved Rows 0 & 1 ---
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm12, qword [rcx + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm13, qword [rcx + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm14, qword [rcx + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vpmovsxbd ymm15, qword [rcx + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s01_f16
    vbroadcastss ymm9,  dword [rdi + r14*4]
    vbroadcastss ymm13, dword [r8 + r14*4]
    jmp     .s01_ok
.s01_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r8 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s01_ok:
    vfmadd231ps ymm0, ymm8,  ymm9
    vfmadd231ps ymm1, ymm12, ymm13

    ; --- Interleaved Rows 2 & 3 ---
    vpmovsxbd ymm8,  qword [rdx + r13]
    vpmovsxbd ymm12, qword [rsi + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rdx + r13 + 8]
    vpmovsxbd ymm13, qword [rsi + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rdx + r13 + 16]
    vpmovsxbd ymm14, qword [rsi + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rdx + r13 + 24]
    vpmovsxbd ymm15, qword [rsi + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s23_f16
    vbroadcastss ymm9,  dword [r9 + r14*4]
    vbroadcastss ymm13, dword [r10 + r14*4]
    jmp     .s23_ok
.s23_f16:
    movzx   ebx, word [r9 + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s23_ok:
    vfmadd231ps ymm2, ymm8,  ymm9
    vfmadd231ps ymm3, ymm12, ymm13

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
%endif

    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax

    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit
.row1_lp:
    mov     rax, [rsp + 32]
    lea     rdi, [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ebp, [rsp + 40]
.blk1_lp:
%if AVX1_ONLY
    vpmovsxbd xmm8,  dword [rax + r13]
    vpmovsxbd xmm9,  dword [rax + r13 + 4]
    vpmovsxbd xmm10, dword [rax + r13 + 8]
    vpmovsxbd xmm11, dword [rax + r13 + 12]
    vcvtdq2ps xmm8,  xmm8
    vcvtdq2ps xmm9,  xmm9
    vcvtdq2ps xmm10, xmm10
    vcvtdq2ps xmm11, xmm11
    vmulps    xmm8,  xmm8,  [r11 + r12]
    vmulps    xmm9,  xmm9,  [r11 + r12 + 16]
    vmulps    xmm10, xmm10, [r11 + r12 + 32]
    vmulps    xmm11, xmm11, [r11 + r12 + 48]
    vaddps    xmm8,  xmm8,  xmm9
    vaddps    xmm10, xmm10, xmm11
    vaddps    xmm8,  xmm8,  xmm10

    vpmovsxbd xmm12, dword [rax + r13 + 16]
    vpmovsxbd xmm13, dword [rax + r13 + 20]
    vpmovsxbd xmm14, dword [rax + r13 + 24]
    vpmovsxbd xmm15, dword [rax + r13 + 28]
    vcvtdq2ps xmm12, xmm12
    vcvtdq2ps xmm13, xmm13
    vcvtdq2ps xmm14, xmm14
    vcvtdq2ps xmm15, xmm15
    vmulps    xmm12, xmm12, [r11 + r12 + 64]
    vmulps    xmm13, xmm13, [r11 + r12 + 80]
    vmulps    xmm14, xmm14, [r11 + r12 + 96]
    vmulps    xmm15, xmm15, [r11 + r12 + 112]
    vaddps    xmm12, xmm12, xmm13
    vaddps    xmm14, xmm14, xmm15
    vaddps    xmm12, xmm12, xmm14
    vaddps    xmm8,  xmm8,  xmm12

    test    ebp, ebp
    jnz     .s1_f16
    vmovss  xmm12, [rdi + r14*4]
    vshufps xmm12, xmm12, xmm12, 0x00
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    vcvtph2ps xmm12, xmm12
    vshufps xmm12, xmm12, xmm12, 0x00
.s1_ok:
    vmulps  xmm8, xmm8, xmm12
    vaddps  xmm0, xmm0, xmm8

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vmulps    ymm8,  ymm8,  [r11 + r12]
    vfmadd231ps ymm8, ymm9,  [r11 + r12 + 32]
    vfmadd231ps ymm8, ymm10, [r11 + r12 + 64]
    vfmadd231ps ymm8, ymm11, [r11 + r12 + 96]
    test    ebp, ebp
    jnz     .s1_f16
    vbroadcastss ymm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12
.s1_ok:
    vfmadd231ps ymm0, ymm8, ymm12

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; float dot_f32_avx2(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128)
; ----------------------------------------------------------------------------
dot_f32_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
%if AVX1_ONLY
    vmulps  ymm4, ymm4, [rsi + rax]
    vmulps  ymm5, ymm5, [rsi + rax + 32]
    vmulps  ymm6, ymm6, [rsi + rax + 64]
    vmulps  ymm7, ymm7, [rsi + rax + 96]
    vaddps  ymm0, ymm0, ymm4
    vaddps  ymm1, ymm1, ymm5
    vaddps  ymm2, ymm2, ymm6
    vaddps  ymm3, ymm3, ymm7
%else
    vfmadd231ps ymm0, ymm4, [rsi + rax]
    vfmadd231ps ymm1, ymm5, [rsi + rax + 32]
    vfmadd231ps ymm2, ymm6, [rsi + rax + 64]
    vfmadd231ps ymm3, ymm7, [rsi + rax + 96]
%endif
    add     rax, 128
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_avx2:
%if AVX1_ONLY
    vshufps xmm0, xmm0, xmm0, 0x00
    vinsertf128 ymm0, ymm0, xmm0, 1
%else
    vbroadcastss ymm0, xmm0
%endif
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
%if AVX1_ONLY
    vmulps  ymm5, ymm0, [rsi + rax]
    vmulps  ymm6, ymm0, [rsi + rax + 32]
    vmulps  ymm7, ymm0, [rsi + rax + 64]
    vmulps  ymm8, ymm0, [rsi + rax + 96]
    vaddps  ymm1, ymm1, ymm5
    vaddps  ymm2, ymm2, ymm6
    vaddps  ymm3, ymm3, ymm7
    vaddps  ymm4, ymm4, ymm8
%else
    vfmadd231ps ymm1, ymm0, [rsi + rax]
    vfmadd231ps ymm2, ymm0, [rsi + rax + 32]
    vfmadd231ps ymm3, ymm0, [rsi + rax + 64]
    vfmadd231ps ymm4, ymm0, [rsi + rax + 96]
%endif
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q4_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Per-row split Q4_0 layout (block_size = 32):
;   [row + 0 .. K/2 - 1]     : packed nibbles (byte j: lo=w[j]+8, hi=w[j+16]+8)
;   [row + K/2 .. row_stride]: K/32 IEEE-754 FP16 scales
; ----------------------------------------------------------------------------
dequant_row_q4_0:
    mov     r8, rdx
    shr     r8, 1
    add     r8, rdi                     ; scales_ptr = row_ptr + (K >> 1)
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    vmovdqa xmm14, [rel q4_mask_0f_16]
    vmovdqa xmm15, [rel q4_bias_8_16]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    movzx   r11d, word [r8 + rax*2]     ; fp16 scale[b]
    vmovd   xmm4, r11d
    vcvtph2ps xmm4, xmm4
%if AVX1_ONLY
    vshufps xmm4, xmm4, xmm4, 0x00
%else
    vbroadcastss ymm4, xmm4
%endif
    mov     r9, rax
    shl     r9, 4                       ; b * 16 (packed byte offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out f32 offset)

    vmovdqu xmm0, [rdi + r9]
    vpand   xmm1, xmm0, xmm14           ; u_lo[0..15]
    vpsrlw  xmm2, xmm0, 4
    vpand   xmm2, xmm2, xmm14           ; u_hi[0..15]
    vpsubb  xmm1, xmm1, xmm15           ; q[0..15] in [-8..7]
    vpsubb  xmm2, xmm2, xmm15           ; q[16..31] in [-8..7]

%if AVX1_ONLY
    vpmovsxbd xmm5, xmm1
    vpsrldq   xmm6, xmm1, 4
    vpmovsxbd xmm6, xmm6
    vpsrldq   xmm7, xmm1, 8
    vpmovsxbd xmm7, xmm7
    vpsrldq   xmm8, xmm1, 12
    vpmovsxbd xmm8, xmm8
    vcvtdq2ps xmm5, xmm5
    vcvtdq2ps xmm6, xmm6
    vcvtdq2ps xmm7, xmm7
    vcvtdq2ps xmm8, xmm8
    vmulps    xmm5, xmm5, xmm4
    vmulps    xmm6, xmm6, xmm4
    vmulps    xmm7, xmm7, xmm4
    vmulps    xmm8, xmm8, xmm4
    vmovups   [rsi + r10], xmm5
    vmovups   [rsi + r10 + 16], xmm6
    vmovups   [rsi + r10 + 32], xmm7
    vmovups   [rsi + r10 + 48], xmm8

    vpmovsxbd xmm5, xmm2
    vpsrldq   xmm6, xmm2, 4
    vpmovsxbd xmm6, xmm6
    vpsrldq   xmm7, xmm2, 8
    vpmovsxbd xmm7, xmm7
    vpsrldq   xmm8, xmm2, 12
    vpmovsxbd xmm8, xmm8
    vcvtdq2ps xmm5, xmm5
    vcvtdq2ps xmm6, xmm6
    vcvtdq2ps xmm7, xmm7
    vcvtdq2ps xmm8, xmm8
    vmulps    xmm5, xmm5, xmm4
    vmulps    xmm6, xmm6, xmm4
    vmulps    xmm7, xmm7, xmm4
    vmulps    xmm8, xmm8, xmm4
    vmovups   [rsi + r10 + 64], xmm5
    vmovups   [rsi + r10 + 80], xmm6
    vmovups   [rsi + r10 + 96], xmm7
    vmovups   [rsi + r10 + 112], xmm8
%else
    vpmovsxbd ymm5, xmm1
    vpsrldq   xmm6, xmm1, 8
    vpmovsxbd ymm6, xmm6
    vpmovsxbd ymm7, xmm2
    vpsrldq   xmm8, xmm2, 8
    vpmovsxbd ymm8, xmm8
    vcvtdq2ps ymm5, ymm5
    vcvtdq2ps ymm6, ymm6
    vcvtdq2ps ymm7, ymm7
    vcvtdq2ps ymm8, ymm8
    vmulps    ymm5, ymm5, ymm4
    vmulps    ymm6, ymm6, ymm4
    vmulps    ymm7, ymm7, ymm4
    vmulps    ymm8, ymm8, ymm4
    vmovups   [rsi + r10], ymm5
    vmovups   [rsi + r10 + 32], ymm6
    vmovups   [rsi + r10 + 64], ymm7
    vmovups   [rsi + r10 + 96], ymm8
%endif

    inc     rax
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; void matmul_q4_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; 4-row register-blocked loop + 1-row tail loop.
; Uses unaligned loads (row_stride = 18*(K/32) is not 64B-aligned).
; ----------------------------------------------------------------------------
%if FAST_Q8
%macro Q4_Q8_1ROW 2
    vmovdqu    xmm8, [%1 + rbx*8]
    vpand      xmm9, xmm8, xmm12
    vpsrlw     xmm8, xmm8, 4
    vpand      xmm8, xmm8, xmm12
    vpmaddubsw %2,   xmm9, xmm14
    vpmaddubsw xmm8, xmm8, xmm15
    vpaddw     %2,   %2,   xmm8
    vpmaddwd   %2,   %2,   xmm13
%endmacro

matmul_q4_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = w_cur
    ; [rsp + 40] = K_half (K >> 1)

    mov     rax, r9
    sub     rax, r8
    jle     .exit
    mov     [rsp + 8], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, rcx
    shr     rax, 1                      ; K_half = K >> 1
    mov     [rsp + 40], rax
    mov     rbx, rcx
    shr     rbx, 4                      ; K >> 4 (= 2 * n_blocks)
    mov     r15, rbx
    add     rbx, rax                    ; row_stride = (K >> 1) + (K >> 4)
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    mov     rax, r8
    imul    rax, rbx
    add     rax, rdi
    mov     [rsp + 32], rax

    lea     r12, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    lea     rdi, [rel q8_xsum]
    vmovdqa xmm12, [rel q4_mask_0f_16]
    vmovdqa xmm13, [rel q8_one16_8]

align 16
.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    mov     r14, [rsp + 40]             ; K_half
    lea     r8,  [rax + r14]            ; s0
    lea     r9,  [rcx + r14]            ; s1
    lea     r10, [rdx + r14]            ; s2
    lea     r11, [rsi + r14]            ; s3

    vxorps  xmm0, xmm0, xmm0
    xor     ebx, ebx                    ; b * 2
    xor     r13d, r13d                  ; b * 32

align 16
.blk4_lp:
    vmovdqa xmm14, [r12 + r13]          ; xq[0..15]
    vmovdqa xmm15, [r12 + r13 + 16]     ; xq[16..31]

    Q4_Q8_1ROW rax, xmm4
    Q4_Q8_1ROW rcx, xmm5
    Q4_Q8_1ROW rdx, xmm6
    Q4_Q8_1ROW rsi, xmm7

    vphaddd xmm4, xmm4, xmm5
    vphaddd xmm6, xmm6, xmm7
    vphaddd xmm4, xmm4, xmm6            ; [dot0, dot1, dot2, dot3]

    vmovd   xmm8, [rdi + rbx*2]         ; q8_xsum[b] = 8 * sum(xq)
    vpshufd xmm8, xmm8, 0x00
    vpsubd  xmm4, xmm4, xmm8
    vcvtdq2ps xmm4, xmm4

    movzx   r14d, word [r8  + rbx]
    vmovd   xmm5, r14d
    movzx   r14d, word [r9  + rbx]
    vpinsrw xmm5, xmm5, r14d, 1
    movzx   r14d, word [r10 + rbx]
    vpinsrw xmm5, xmm5, r14d, 2
    movzx   r14d, word [r11 + rbx]
    vpinsrw xmm5, xmm5, r14d, 3
    vcvtph2ps xmm5, xmm5                ; [s0, s1, s2, s3]

    vmovss  xmm6, [rbp + rbx*2]         ; q8_xs[b]
    vshufps xmm6, xmm6, xmm6, 0x00
    vmulps  xmm5, xmm5, xmm6
%if AVX1_ONLY
    vmulps  xmm4, xmm4, xmm5
    vaddps  xmm0, xmm0, xmm4
%else
    vfmadd231ps xmm0, xmm4, xmm5
%endif

    add     r13, 32
    add     rbx, 2
    cmp     rbx, r15
    jb      .blk4_lp

    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax
    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit

.row1_lp:
    mov     rax, [rsp + 32]             ; w_cur
    mov     r8,  [rsp + 40]
    add     r8,  rax                    ; s_cur
    vxorps  xmm0, xmm0, xmm0
    xor     ebx, ebx                    ; b * 2
    xor     r13d, r13d                  ; b * 32

.blk1_lp:
    vmovdqu    xmm4, [rax + rbx*8]
    vpand      xmm5, xmm4, xmm12
    vpsrlw     xmm4, xmm4, 4
    vpand      xmm4, xmm4, xmm12
    vpmaddubsw xmm5, xmm5, [r12 + r13]
    vpmaddubsw xmm4, xmm4, [r12 + r13 + 16]
    vpaddw     xmm4, xmm4, xmm5
    vpmaddwd   xmm4, xmm4, xmm13
    vphaddd    xmm4, xmm4, xmm4
    vphaddd    xmm4, xmm4, xmm4
    vmovd      r14d, xmm4
    sub        r14d, [rdi + rbx*2]
    vcvtsi2ss  xmm4, xmm4, r14d

    movzx      r14d, word [r8 + rbx]
    vmovd      xmm5, r14d
    vcvtph2ps  xmm5, xmm5
    vmulss     xmm5, xmm5, [rbp + rbx*2]
%if AVX1_ONLY
    vmulss     xmm4, xmm4, xmm5
    vaddss     xmm0, xmm0, xmm4
%else
    vfmadd231ss xmm0, xmm4, xmm5
%endif

    add     r13, 32
    add     rbx, 2
    cmp     rbx, r15
    jb      .blk1_lp

    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%else
; FAST_Q8=0: Q4_0 x FP32 reference 4-row + 1-row tail
%if AVX1_ONLY
%macro Q4_F32_HALF_AVX1 3
    ; %1 = row ptr, %2 = 0 (u_lo) or 4 (u_hi shift), %3 = dst/acc xmm8..11
    vmovdqu xmm12, [%1 + rbx*8]
%if %2
    vpsrlw  xmm12, xmm12, 4
%endif
    vpand   xmm12, xmm12, xmm14
    vpsubb  xmm12, xmm12, xmm15
    vpmovsxbd xmm13, xmm12
    vcvtdq2ps xmm13, xmm13
    vmulps    xmm13, xmm13, xmm4
%if %2 == 0
    vmovaps   %3, xmm13
%else
    vaddps    %3, %3, xmm13
%endif
    vpsrldq   xmm12, xmm12, 4
    vpmovsxbd xmm13, xmm12
    vcvtdq2ps xmm13, xmm13
    vmulps    xmm13, xmm13, xmm5
    vaddps    %3, %3, xmm13
    vpsrldq   xmm12, xmm12, 4
    vpmovsxbd xmm13, xmm12
    vcvtdq2ps xmm13, xmm13
    vmulps    xmm13, xmm13, xmm6
    vaddps    %3, %3, xmm13
    vpsrldq   xmm12, xmm12, 4
    vpmovsxbd xmm13, xmm12
    vcvtdq2ps xmm13, xmm13
    vmulps    xmm13, xmm13, xmm7
    vaddps    %3, %3, xmm13
%endmacro
%else
%macro Q4_F32_ROW_AVX2 3
    vmovdqu   xmm12, [%1 + rbx*8]
    vpand     xmm13, xmm12, xmm14
    vpsrlw    xmm12, xmm12, 4
    vpand     xmm12, xmm12, xmm14
    vpsubb    xmm13, xmm13, xmm15
    vpsubb    xmm12, xmm12, xmm15

    vpmovsxbd ymm8,  xmm13
    vpsrldq   xmm13, xmm13, 8
    vpmovsxbd ymm9,  xmm13
    vpmovsxbd ymm10, xmm12
    vpsrldq   xmm12, xmm12, 8
    vpmovsxbd ymm11, xmm12

    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11

    vmulps      ymm8, ymm8,  ymm4
    vfmadd231ps ymm8, ymm9,  ymm5
    vfmadd231ps ymm8, ymm10, ymm6
    vfmadd231ps ymm8, ymm11, ymm7

    movzx     r14d, word [%2 + rbx]
    vmovd     xmm9, r14d
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    vfmadd231ps %3, ymm8, ymm9
%endmacro
%endif

matmul_q4_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56

    mov     rax, r9
    sub     rax, r8
    jle     .exit
    mov     [rsp + 8], rax              ; rows_left

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx              ; out_ptr

    mov     rax, rcx
    shr     rax, 1
    mov     [rsp + 40], rax             ; K_half
    mov     rbx, rcx
    shr     rbx, 4
    mov     r15, rbx                    ; K >> 4 (= 2 * n_blocks)
    add     rbx, rax                    ; row_stride
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax             ; stride4

    mov     rax, r8
    imul    rax, rbx
    add     rax, rdi
    mov     [rsp + 32], rax             ; w_cur
    mov     r12, rsi                    ; x_f32
    vmovdqa xmm14, [rel q4_mask_0f_16]
    vmovdqa xmm15, [rel q4_bias_8_16]

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    mov     r14, [rsp + 40]
    lea     r8,  [rax + r14]            ; s0
    lea     r9,  [rcx + r14]            ; s1
    lea     r10, [rdx + r14]            ; s2
    lea     r11, [rsi + r14]            ; s3

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b * 2
    xor     r13d, r13d                  ; b * 128

.blk4_lp:
%if AVX1_ONLY
    vmovups xmm4, [r12 + r13]
    vmovups xmm5, [r12 + r13 + 16]
    vmovups xmm6, [r12 + r13 + 32]
    vmovups xmm7, [r12 + r13 + 48]
    Q4_F32_HALF_AVX1 rax, 0, xmm8
    Q4_F32_HALF_AVX1 rcx, 0, xmm9
    Q4_F32_HALF_AVX1 rdx, 0, xmm10
    Q4_F32_HALF_AVX1 rsi, 0, xmm11

    vmovups xmm4, [r12 + r13 + 64]
    vmovups xmm5, [r12 + r13 + 80]
    vmovups xmm6, [r12 + r13 + 96]
    vmovups xmm7, [r12 + r13 + 112]
    Q4_F32_HALF_AVX1 rax, 4, xmm8
    Q4_F32_HALF_AVX1 rcx, 4, xmm9
    Q4_F32_HALF_AVX1 rdx, 4, xmm10
    Q4_F32_HALF_AVX1 rsi, 4, xmm11

    movzx   r14d, word [r8 + rbx]
    vmovd   xmm12, r14d
    vcvtph2ps xmm12, xmm12
    vshufps xmm12, xmm12, xmm12, 0x00
    vmulps  xmm8, xmm8, xmm12
    vaddps  xmm0, xmm0, xmm8

    movzx   r14d, word [r9 + rbx]
    vmovd   xmm12, r14d
    vcvtph2ps xmm12, xmm12
    vshufps xmm12, xmm12, xmm12, 0x00
    vmulps  xmm9, xmm9, xmm12
    vaddps  xmm1, xmm1, xmm9

    movzx   r14d, word [r10 + rbx]
    vmovd   xmm12, r14d
    vcvtph2ps xmm12, xmm12
    vshufps xmm12, xmm12, xmm12, 0x00
    vmulps  xmm10, xmm10, xmm12
    vaddps  xmm2, xmm2, xmm10

    movzx   r14d, word [r11 + rbx]
    vmovd   xmm12, r14d
    vcvtph2ps xmm12, xmm12
    vshufps xmm12, xmm12, xmm12, 0x00
    vmulps  xmm11, xmm11, xmm12
    vaddps  xmm3, xmm3, xmm11
%else
    vmovups ymm4, [r12 + r13]
    vmovups ymm5, [r12 + r13 + 32]
    vmovups ymm6, [r12 + r13 + 64]
    vmovups ymm7, [r12 + r13 + 96]

    Q4_F32_ROW_AVX2 rax, r8,  ymm0
    Q4_F32_ROW_AVX2 rcx, r9,  ymm1
    Q4_F32_ROW_AVX2 rdx, r10, ymm2
    Q4_F32_ROW_AVX2 rsi, r11, ymm3
%endif

    add     r13, 128
    add     rbx, 2
    cmp     rbx, r15
    jb      .blk4_lp

%if AVX1_ONLY
    vhaddps xmm0, xmm0, xmm1
    vhaddps xmm2, xmm2, xmm3
    vhaddps xmm0, xmm0, xmm2
%else
    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
%endif
    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax
    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit

.row1_lp:
    mov     rax, [rsp + 32]
    mov     r8,  [rsp + 40]
    add     r8,  rax                    ; s_cur
    vxorps  ymm0, ymm0, ymm0
    xor     ebx, ebx
    xor     r13d, r13d

.blk1_lp:
%if AVX1_ONLY
    vmovups xmm4, [r12 + r13]
    vmovups xmm5, [r12 + r13 + 16]
    vmovups xmm6, [r12 + r13 + 32]
    vmovups xmm7, [r12 + r13 + 48]
    Q4_F32_HALF_AVX1 rax, 0, xmm8

    vmovups xmm4, [r12 + r13 + 64]
    vmovups xmm5, [r12 + r13 + 80]
    vmovups xmm6, [r12 + r13 + 96]
    vmovups xmm7, [r12 + r13 + 112]
    Q4_F32_HALF_AVX1 rax, 4, xmm8

    movzx   r14d, word [r8 + rbx]
    vmovd   xmm12, r14d
    vcvtph2ps xmm12, xmm12
    vshufps xmm12, xmm12, xmm12, 0x00
    vmulps  xmm8, xmm8, xmm12
    vaddps  xmm0, xmm0, xmm8
%else
    vmovups ymm4, [r12 + r13]
    vmovups ymm5, [r12 + r13 + 32]
    vmovups ymm6, [r12 + r13 + 64]
    vmovups ymm7, [r12 + r13 + 96]
    Q4_F32_ROW_AVX2 rax, r8, ymm0
%endif
    add     r13, 128
    add     rbx, 2
    cmp     rbx, r15
    jb      .blk1_lp

%if AVX1_ONLY
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; void matmul_f32_range(const float *W_f32, const float *x_f32, float *out_f32,
;                       uint64 K, uint64 r0, uint64 r1)
; rdi = W_f32, rsi = x_f32, rdx = out_f32, rcx = K (multiple of 32), r8 = r0, r9 = r1
; ----------------------------------------------------------------------------
matmul_f32_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rbx, r9
    sub     rbx, r8                     ; rows_left = r1 - r0
    jle     .exit

    mov     r15, rcx                    ; K
    lea     rbp, [rcx * 4]              ; row_stride_bytes = K * 4
    mov     rax, r8
    imul    rax, rbp
    lea     r12, [rdi + rax]            ; w_cur = W_f32 + r0 * K * 4
    mov     r13, rsi                    ; x_f32
    lea     r14, [rdx + r8 * 4]         ; out_ptr = out_f32 + r0 * 4

.lp:
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r15
    call    dot_f32_avx2
    vmovss  [r14], xmm0
    add     r12, rbp
    add     r14, 4
    dec     rbx
    jnz     .lp

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; float dot_f32_f16_avx2(const float *q_f32, const uint16 *k_f16, uint64 n) -> xmm0
; rdi = q_f32, rsi = k_f16, rdx = n (multiple of 32)
; ----------------------------------------------------------------------------
dot_f32_f16_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 1                      ; n_bytes_f16 = n * 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vcvtph2ps ymm4, [rsi + rax]
    vcvtph2ps ymm5, [rsi + rax + 16]
    vcvtph2ps ymm6, [rsi + rax + 32]
    vcvtph2ps ymm7, [rsi + rax + 48]
%if AVX1_ONLY
    vmulps  ymm4, ymm4, [rdi + rax*2]
    vmulps  ymm5, ymm5, [rdi + rax*2 + 32]
    vmulps  ymm6, ymm6, [rdi + rax*2 + 64]
    vmulps  ymm7, ymm7, [rdi + rax*2 + 96]
    vaddps  ymm0, ymm0, ymm4
    vaddps  ymm1, ymm1, ymm5
    vaddps  ymm2, ymm2, ymm6
    vaddps  ymm3, ymm3, ymm7
%else
    vfmadd231ps ymm0, ymm4, [rdi + rax*2]
    vfmadd231ps ymm1, ymm5, [rdi + rax*2 + 32]
    vfmadd231ps ymm2, ymm6, [rdi + rax*2 + 64]
    vfmadd231ps ymm3, ymm7, [rdi + rax*2 + 96]
%endif
    add     rax, 64
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_f16_avx2(float *dst_f32, const uint16 *v_f16, uint64 n, float alpha)
; rdi = dst_f32, rsi = v_f16, rdx = n (multiple of 32), xmm0 = alpha
; dst_f32[i] += alpha * float(v_f16[i])
; ----------------------------------------------------------------------------
saxpy_f32_f16_avx2:
%if AVX1_ONLY
    vshufps xmm7, xmm0, xmm0, 0x00
    vinsertf128 ymm7, ymm7, xmm7, 1
%else
    vbroadcastss ymm7, xmm0
%endif
    shl     rdx, 1                      ; n_bytes_f16 = n * 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vcvtph2ps ymm0, [rsi + rax]
    vcvtph2ps ymm1, [rsi + rax + 16]
    vcvtph2ps ymm2, [rsi + rax + 32]
    vcvtph2ps ymm3, [rsi + rax + 48]
%if AVX1_ONLY
    vmulps  ymm0, ymm0, ymm7
    vmulps  ymm1, ymm1, ymm7
    vmulps  ymm2, ymm2, ymm7
    vmulps  ymm3, ymm3, ymm7
    vaddps  ymm0, ymm0, [rdi + rax*2]
    vaddps  ymm1, ymm1, [rdi + rax*2 + 32]
    vaddps  ymm2, ymm2, [rdi + rax*2 + 64]
    vaddps  ymm3, ymm3, [rdi + rax*2 + 96]
%else
    vfmadd213ps ymm0, ymm7, [rdi + rax*2]
    vfmadd213ps ymm1, ymm7, [rdi + rax*2 + 32]
    vfmadd213ps ymm2, ymm7, [rdi + rax*2 + 64]
    vfmadd213ps ymm3, ymm7, [rdi + rax*2 + 96]
%endif
    vmovups [rdi + rax*2], ymm0
    vmovups [rdi + rax*2 + 32], ymm1
    vmovups [rdi + rax*2 + 64], ymm2
    vmovups [rdi + rax*2 + 96], ymm3
    add     rax, 64
    jmp     .lp
.done:
    ret

section .rodata
align 16
q4_mask_0f_16: times 16 db 0x0F
q4_bias_8_16:  times 16 db 8
%if FAST_Q8
align 32
q8_pack_perm:  dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:   dd 0x7FFFFFFF
q8_f127:       dd 127.0
q8_inv_127:    dd 0.007874015748031496       ; 1.0f / 127.0f
q8_one16:      dw 1
q8_one_u8:     db 1
q8_min_i8:     db -127
align 16
q8_one16_8:    times 8 dw 1
q8_ones_u8_16: times 16 db 1
q8_min_i8_16:  times 16 db -127
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
alignb 64
q8_xsum:      resd (Q8_MAX_K / 32)
%endif
