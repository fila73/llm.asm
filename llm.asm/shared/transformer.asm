; ============================================================================
; transformer.asm — Full Qwen3-0.6B Transformer Forward Pass & Model Loader
;
; Implements exact Qwen3 architecture:
;   - Q8_0 tied embeddings + LM head
;   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
;     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
;     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
;   - Final RMSNorm -> tied LM head logits
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef BARE_METAL
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
%endif
extern sys_mmap_anon
extern sys_munmap

extern init_rope_freqs
extern compute_rope_cs
extern rope_apply_avx2
extern rope_apply_partial_avx2
extern rmsnorm_avx2
extern rmsnorm_gated
extern softmax_avx2
extern silu_mul_avx2
extern vec_mul_sigmoid_avx2
extern vec_add_avx2
extern deltanet_conv1d_silu
extern deltanet_prep_gates
extern deltanet_l2norm_heads
extern fast_sigmoid_scalar

extern matmul_set_fp16
extern dequant_row_q8_0
extern dequant_row_q4_0
extern dot_f32_avx2
extern saxpy_f32_avx2
extern dot_f32_f16_avx2
extern saxpy_f32_f16_avx2
extern moe_topk_select

extern tp_matmul_q8_0
extern tp_matmul_q4_0
extern tp_matmul_f32
extern tp_deltanet
%if FAST_Q8
extern tp_gqa_attn
%endif

section .text

global g_ctx
global model_init
global g_model_err
global model_free
global model_reset_state
global transformer_forward
global deltanet_range
%if FAST_Q8
global gqa_attn_range
%endif

; Helper macro: align reg up to 64 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

; ----------------------------------------------------------------------------
; Linux:      int64 model_init(const char *path, uint64 max_seq_override)
; Bare-Metal: int64 model_init(const void *base, uint64 size, uint64 max_seq_override)
; Returns 0 on success, negative error code on failure.
; ----------------------------------------------------------------------------
model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes (48) + 152 + 8(ret) = 208 (16B aligned)

    lea     rbx, [rel g_ctx]
%ifdef BARE_METAL
    mov     r15, rdi                    ; base ptr in physical RAM
    mov     r14, rsi                    ; size
    mov     r12, rdx                    ; max_seq_override
%else
    mov     r12, rsi                    ; max_seq_override

    ; Open .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     r13, rax                    ; fd

    ; fstat to get file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file size

    ; mmap entire .asmbin read-only
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

    ; Close fd (mmap keeps mapping alive)
    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap
%endif

    ; Verify header magic and version (v1, v2, v3, or v4)
    lea     rdi, [rel hc_msg_magic]
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_hdr_msg
    mov     eax, [r15 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V2
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V3
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V4
    jne     .err_hdr_msg
.ver_ok:
    mov     [rbx + CTX_VERSION], rax
    mov     edx, [r15 + HDR_FLAGS]
    mov     [rbx + CTX_FLAGS], rdx

    xor     ecx, ecx
    test    edx, HDR_FLAG_FP16_SCALES
    setnz   cl
    cmp     eax, ASMBIN_VERSION_V2
    jb      .store_scale_mode
    cmp     eax, ASMBIN_VERSION_V2
    je      .force_fp16
    jmp     .store_scale_mode
.force_fp16:
    mov     ecx, 1
.store_scale_mode:
    mov     [rbx + CTX_FP16_SCALES], ecx
    mov     edx, 3
    add     edx, ecx                    ; 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    mov     [rbx + CTX_SCALE_SHIFT], edx
    mov     edi, ecx
    call    matmul_set_fp16

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; ---- Header sanity checks: every count/size/offset used below must be sane.
    ; On failure rdi = message, stored in g_model_err for the caller to print.
    ; Uses only rax, rcx, rdx, rsi, rdi, r8, r9.
    ; r9 = usable size S: header file_size if set (must not exceed mapped size)
    mov     r9, r14
    mov     rax, [r15 + HDR_FILE_SIZE]
    test    rax, rax
    jz      .hc_size_ok
    lea     rdi, [rel hc_msg_size]
    cmp     rax, r14
    ja      .err_hdr_msg
    mov     r9, rax
.hc_size_ok:
    ; dims / counts that size buffers or loops must be non-zero
    lea     rdi, [rel hc_msg_zero]
    lea     rsi, [rel hc_nz_fields]
    xor     ecx, ecx
.hc_nz_lp:
    movzx   eax, byte [rsi + rcx]
    cmp     dword [r15 + rax], 0
    je      .err_hdr_msg
    inc     ecx
    cmp     ecx, HC_NZ_COUNT
    jb      .hc_nz_lp
    ; GQA: n_kv_heads <= n_heads and divides it
    lea     rdi, [rel hc_msg_heads]
    mov     eax, [r15 + HDR_N_HEADS]
    mov     ecx, [r15 + HDR_N_KV_HEADS]
    cmp     ecx, eax
    ja      .err_hdr_msg
    xor     edx, edx
    div     ecx                         ; ecx != 0 (checked above)
    test    edx, edx
    jnz     .err_hdr_msg
    ; merge hash table size is fixed at compile time by HT_SHIFT
    lea     rdi, [rel hc_msg_ht]
    cmp     dword [r15 + HDR_HT_MASK], HT_MASK_EXPECT
    jne     .err_hdr_msg
%if FAST_Q8
    ; activation K dims must fit the int8 quantization buffers
    lea     rdi, [rel hc_msg_kdim]
    cmp     dword [r15 + HDR_DIM], MODEL_MAX_K
    ja      .err_hdr_msg
    cmp     dword [r15 + HDR_HIDDEN_DIM], MODEL_MAX_K
    ja      .err_hdr_msg
    mov     eax, [r15 + HDR_N_HEADS]
    mov     ecx, [r15 + HDR_HEAD_DIM]
    imul    rax, rcx
    cmp     rax, MODEL_MAX_K
    ja      .err_hdr_msg
%endif
    ; section offsets: non-zero and inside the file
    lea     rdi, [rel hc_msg_off]
    lea     rsi, [rel hc_off_fields]
    xor     ecx, ecx
.hc_off_lp:
    movzx   eax, byte [rsi + rcx]
    mov     rax, [r15 + rax]
    test    rax, rax
    jz      .err_hdr_msg
    cmp     rax, r9
    jae     .err_hdr_msg
    inc     ecx
    cmp     ecx, HC_OFF_COUNT
    jb      .hc_off_lp
    ; off_layers + n_layers * layer_stride <= S (stride is 0 for v4)
    mov     eax, [r15 + HDR_N_LAYERS]
    mul     qword [r15 + HDR_LAYER_STRIDE]
    jc      .err_hdr_msg                ; product overflowed 64 bits
    add     rax, [r15 + HDR_OFF_LAYERS]
    jc      .err_hdr_msg
    cmp     rax, r9
    ja      .err_hdr_msg
    ; tokenizer sub-header: 4 offsets relative to off_tokenizer, inside the file
    lea     rdi, [rel hc_msg_tok]
    mov     r8, [r15 + HDR_OFF_TOKENIZER]  ; < S
    lea     rax, [r8 + 32]
    cmp     rax, r9
    ja      .err_hdr_msg
    xor     ecx, ecx
.hc_tok_lp:
    lea     rax, [r15 + r8]
    mov     rax, [rax + rcx*8]
    cmp     rax, r9
    jae     .err_hdr_msg
    add     rax, r8                     ; both < S, no overflow
    cmp     rax, r9
    jae     .err_hdr_msg
    inc     ecx
    cmp     ecx, 4
    jb      .hc_tok_lp
    ; whole merge hash table inside the file
    mov     rax, [r15 + r8 + TOKH_OFF_HT]
    add     rax, r8
    add     rax, 16 * (HT_MASK_EXPECT + 1)
    cmp     rax, r9
    ja      .err_hdr_msg
    ; token offsets table (vocab + 1 uint32) inside the file
    mov     rax, [r15 + r8 + TOKH_OFF_OFFSETS]
    add     rax, r8
    mov     ecx, [r15 + HDR_VOCAB_SIZE]
    lea     rax, [rax + rcx*4 + 4]
    cmp     rax, r9
    ja      .err_hdr_msg
    ; v3+: top_k <= n_experts, untied LM head offset inside the file
    cmp     dword [r15 + HDR_VERSION], ASMBIN_VERSION_V3
    jb      .hc_done
    lea     rdi, [rel hc_msg_moe]
    mov     eax, [r15 + HDR_TOP_K]
    cmp     eax, [r15 + HDR_N_EXPERTS]
    ja      .err_hdr_msg
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .hc_v3_lmh_ok
    lea     rdi, [rel hc_msg_off]
    mov     rax, [r15 + HDR_OFF_LM_HEAD]
    test    rax, rax
    jz      .err_hdr_msg
    cmp     rax, r9
    jae     .err_hdr_msg
.hc_v3_lmh_ok:
    ; v4: rotary_dim <= head_dim, layer offset/type tables and entries inside the file
    cmp     dword [r15 + HDR_VERSION], ASMBIN_VERSION_V4
    jb      .hc_done
    lea     rdi, [rel hc_msg_v4]
    mov     eax, [r15 + HDR_ROTARY_DIM]
    cmp     eax, [r15 + HDR_HEAD_DIM]
    ja      .err_hdr_msg
%if FAST_Q8
    mov     eax, [r15 + HDR_LIN_N_V_HEADS]
    mov     ecx, [r15 + HDR_LIN_V_HEAD_DIM]
    imul    rax, rcx
    cmp     rax, MODEL_MAX_K
    ja      .err_hdr_msg
    cmp     dword [r15 + HDR_SHARED_HID_DIM], MODEL_MAX_K
    ja      .err_hdr_msg
%endif
    mov     ecx, [r15 + HDR_N_LAYERS]
    mov     rax, [r15 + HDR_OFF_LAYER_TYPES]
    cmp     rax, r9
    jae     .err_hdr_msg
    add     rax, rcx                    ; + n_layers bytes
    cmp     rax, r9
    ja      .err_hdr_msg
    mov     r8, [r15 + HDR_OFF_LAYER_OFFSETS]
    cmp     r8, r9
    jae     .err_hdr_msg
    lea     rax, [r8 + rcx*8]           ; + n_layers qwords
    cmp     rax, r9
    ja      .err_hdr_msg
    add     r8, r15                     ; r8 = &layer_offsets[0]
    xor     edx, edx
.hc_lofs_lp:
    cmp     rdx, rcx
    jae     .hc_done
    mov     rax, [r8 + rdx*8]
    test    rax, rax
    jz      .err_hdr_msg
    cmp     rax, r9
    jae     .err_hdr_msg
    inc     rdx
    jmp     .hc_lofs_lp
.hc_done:

    ; Load scalar dimensions from header
    mov     eax, [r15 + HDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    test    r12, r12
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
    mov     eax, [r15 + HDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax

    ; Resolve pointers into mmap'd .asmbin
    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    add     rax, r15                    ; tok_base
    mov     rcx, [rax + TOKH_OFF_B2T]
    add     rcx, rax
    mov     [rbx + CTX_B2T_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_OFFSETS]
    add     rcx, rax
    mov     [rbx + CTX_TOK_OFFS_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_BYTES]
    add     rcx, rax
    mov     [rbx + CTX_TOK_BYTES_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_HT]
    add     rcx, rax
    mov     [rbx + CTX_HT_PTR], rcx

    mov     rax, [r15 + HDR_OFF_EMBED]
    add     rax, r15
    mov     [rbx + CTX_EMB_PTR], rax
    mov     rax, [r15 + HDR_OFF_LAYERS]
    add     rax, r15
    mov     [rbx + CTX_LAYERS_PTR], rax
    mov     rax, [r15 + HDR_OFF_FINAL_NORM]
    add     rax, r15
    mov     [rbx + CTX_FINAL_NORM_PTR], rax

    ; v3 metadata: MoE parameters, untied LM head, row strides, expert strides
    cmp     qword [rbx + CTX_VERSION], ASMBIN_VERSION_V3
    jb      .meta_v12
    mov     eax, [r15 + HDR_N_EXPERTS]
    mov     [rbx + CTX_N_EXPERTS], rax
    mov     eax, [r15 + HDR_TOP_K]
    mov     [rbx + CTX_TOP_K], rax
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .lmh_tied
    mov     rax, [r15 + HDR_OFF_LM_HEAD]
    add     rax, r15
    mov     [rbx + CTX_LM_HEAD_PTR], rax
    jmp     .meta_strides
.meta_v12:
    mov     qword [rbx + CTX_N_EXPERTS], 0
    mov     qword [rbx + CTX_TOP_K], 0
.lmh_tied:
    mov     rax, [rbx + CTX_EMB_PTR]
    mov     [rbx + CTX_LM_HEAD_PTR], rax

.meta_strides:
    mov     rdi, [rbx + CTX_DIM]
    mov     rsi, [rbx + CTX_FLAGS]
    mov     edx, [rbx + CTX_SCALE_SHIFT]
    call    calc_row_stride
    mov     [rbx + CTX_ROW_STRIDE_DIM], rax

    mov     rdi, [rbx + CTX_Q_DIM]
    mov     rsi, [rbx + CTX_FLAGS]
    mov     edx, [rbx + CTX_SCALE_SHIFT]
    call    calc_row_stride
    mov     [rbx + CTX_ROW_STRIDE_QDIM], rax

    mov     rdi, [rbx + CTX_HIDDEN_DIM]
    mov     rsi, [rbx + CTX_FLAGS]
    mov     edx, [rbx + CTX_SCALE_SHIFT]
    call    calc_row_stride
    mov     [rbx + CTX_ROW_STRIDE_HID], rax

    ; CTX_EXPERT_DOWN_OFF = align64(2 * hidden_dim * CTX_ROW_STRIDE_DIM)
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 1
    imul    rax, [rbx + CTX_ROW_STRIDE_DIM]
    ALIGN64 rax
    mov     [rbx + CTX_EXPERT_DOWN_OFF], rax

    ; CTX_EXPERT_STRIDE = align64(CTX_EXPERT_DOWN_OFF + dim * CTX_ROW_STRIDE_HID)
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, [rbx + CTX_ROW_STRIDE_HID]
    add     rax, rcx
    ALIGN64 rax
    mov     [rbx + CTX_EXPERT_STRIDE], rax

    ; v4 metadata (Qwen3-Next: hybrid DeltaNet + Full Attention + Partial RoPE + Shared Expert)
    cmp     qword [rbx + CTX_VERSION], ASMBIN_VERSION_V4
    jae     .meta_v4

    mov     rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_ROTARY_DIM], rax
    mov     rax, [rbx + CTX_N_LAYERS]
    mov     [rbx + CTX_N_FULL_ATTN], rax
    mov     qword [rbx + CTX_N_LINEAR_ATTN], 0
    mov     qword [rbx + CTX_FULL_ATTN_INTERVAL], 0
    mov     qword [rbx + CTX_LIN_N_K_HEADS], 0
    mov     qword [rbx + CTX_LIN_N_V_HEADS], 0
    mov     qword [rbx + CTX_LIN_K_HEAD_DIM], 0
    mov     qword [rbx + CTX_LIN_V_HEAD_DIM], 0
    mov     qword [rbx + CTX_LIN_CONV_KERNEL], 0
    mov     qword [rbx + CTX_SHARED_HID_DIM], 0
    mov     qword [rbx + CTX_LAYER_OFFSETS_PTR], 0
    mov     qword [rbx + CTX_LAYER_TYPES_PTR], 0
    mov     qword [rbx + CTX_IN_PROJ_BA_QUANT], 0
    mov     qword [rbx + CTX_LIN_KEY_DIM], 0
    mov     qword [rbx + CTX_LIN_VAL_DIM], 0
    mov     qword [rbx + CTX_LIN_CONV_DIM], 0
    mov     qword [rbx + CTX_LIN_QKVZ_DIM], 0
    mov     qword [rbx + CTX_ROW_STRIDE_VAL_DIM], 0
    mov     qword [rbx + CTX_ROW_STRIDE_SHID], 0
    mov     qword [rbx + CTX_DN_CONV_LAYER_BYTES], 0
    mov     qword [rbx + CTX_DN_REC_LAYER_BYTES], 0
    jmp     .arena_calc

.meta_v4:
    mov     eax, [r15 + HDR_FULL_ATTN_INTERVAL]
    mov     [rbx + CTX_FULL_ATTN_INTERVAL], rax
    mov     eax, [r15 + HDR_ROTARY_DIM]
    test    eax, eax
    jnz     .v4_rot_ok
    mov     rax, [rbx + CTX_HEAD_DIM]
.v4_rot_ok:
    mov     [rbx + CTX_ROTARY_DIM], rax
    mov     eax, [r15 + HDR_LIN_N_K_HEADS]
    mov     [rbx + CTX_LIN_N_K_HEADS], rax
    mov     eax, [r15 + HDR_LIN_N_V_HEADS]
    mov     [rbx + CTX_LIN_N_V_HEADS], rax
    mov     eax, [r15 + HDR_LIN_K_HEAD_DIM]
    mov     [rbx + CTX_LIN_K_HEAD_DIM], rax
    mov     eax, [r15 + HDR_LIN_V_HEAD_DIM]
    mov     [rbx + CTX_LIN_V_HEAD_DIM], rax
    mov     eax, [r15 + HDR_LIN_CONV_KERNEL]
    mov     [rbx + CTX_LIN_CONV_KERNEL], rax
    mov     eax, [r15 + HDR_SHARED_HID_DIM]
    mov     [rbx + CTX_SHARED_HID_DIM], rax
    mov     eax, [r15 + HDR_IN_PROJ_BA_QUANT]
    mov     [rbx + CTX_IN_PROJ_BA_QUANT], rax

    mov     rax, [r15 + HDR_OFF_LAYER_OFFSETS]
    add     rax, r15
    mov     [rbx + CTX_LAYER_OFFSETS_PTR], rax
    mov     rax, [r15 + HDR_OFF_LAYER_TYPES]
    add     rax, r15
    mov     [rbx + CTX_LAYER_TYPES_PTR], rax

    mov     rax, [rbx + CTX_LIN_N_K_HEADS]
    imul    rax, [rbx + CTX_LIN_K_HEAD_DIM]
    mov     [rbx + CTX_LIN_KEY_DIM], rax

    mov     rcx, [rbx + CTX_LIN_N_V_HEADS]
    imul    rcx, [rbx + CTX_LIN_V_HEAD_DIM]
    mov     [rbx + CTX_LIN_VAL_DIM], rcx

    lea     rdx, [rax + rax]
    add     rdx, rcx
    mov     [rbx + CTX_LIN_CONV_DIM], rdx
    add     rdx, rcx
    mov     [rbx + CTX_LIN_QKVZ_DIM], rdx

    mov     rdi, [rbx + CTX_LIN_VAL_DIM]
    mov     rsi, [rbx + CTX_FLAGS]
    mov     edx, [rbx + CTX_SCALE_SHIFT]
    call    calc_row_stride
    mov     [rbx + CTX_ROW_STRIDE_VAL_DIM], rax

    mov     rdi, [rbx + CTX_SHARED_HID_DIM]
    mov     rsi, [rbx + CTX_FLAGS]
    mov     edx, [rbx + CTX_SCALE_SHIFT]
    call    calc_row_stride
    mov     [rbx + CTX_ROW_STRIDE_SHID], rax

    mov     rax, [rbx + CTX_LIN_CONV_KERNEL]
    test    rax, rax
    jz      .v4_conv_zero
    dec     rax
    imul    rax, [rbx + CTX_LIN_CONV_DIM]
    shl     rax, 2
.v4_conv_zero:
    mov     [rbx + CTX_DN_CONV_LAYER_BYTES], rax

    mov     rax, [rbx + CTX_LIN_VAL_DIM]
    imul    rax, [rbx + CTX_LIN_K_HEAD_DIM]
    shl     rax, 2
    mov     [rbx + CTX_DN_REC_LAYER_BYTES], rax

    ; Count full_attention and linear_attention layers
    mov     rsi, [rbx + CTX_LAYER_TYPES_PTR]
    mov     rcx, [rbx + CTX_N_LAYERS]
    xor     r8d, r8d                    ; n_full_attn
    xor     r9d, r9d                    ; n_linear_attn
    xor     edx, edx
.cnt_ltype_lp:
    cmp     rdx, rcx
    jae     .cnt_ltype_done
    movzx   eax, byte [rsi + rdx]
    cmp     eax, LAYER_TYPE_FULL_ATTN
    je      .is_full_cnt
    inc     r9
    jmp     .cnt_ltype_next
.is_full_cnt:
    inc     r8
.cnt_ltype_next:
    inc     rdx
    jmp     .cnt_ltype_lp
.cnt_ltype_done:
    mov     [rbx + CTX_N_FULL_ATTN], r8
    mov     [rbx + CTX_N_LINEAR_ATTN], r9

.arena_calc:

    ; Compute single anonymous mmap arena size for all activation buffers + KV cache
    ; First pass: compute exact aligned offsets (stored temporarily as relative offsets!)
    xor     rbp, rbp                    ; running offset = 0

    %macro ALLOC_BUF 2
        ALIGN64 rbp
        mov     [rbx + %1], rbp
        add     rbp, %2
    %endmacro

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2                      ; dim * 4
    ALLOC_BUF CTX_BUF_X, rax
    ALLOC_BUF CTX_BUF_XB, rax

    ; Place buf_q, [optional buf_attn_gate], buf_k, buf_v CONTIGUOUSLY so Q+[Gate]+K+V execute in ONE fused matmul!
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_Q, rax
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_ATTN_GATE
    jnz     .alloc_attn_gate
    ALLOC_BUF CTX_BUF_ATTN_GATE, 0
    jmp     .alloc_kv_tmp
.alloc_attn_gate:
    ALLOC_BUF CTX_BUF_ATTN_GATE, rax
.alloc_kv_tmp:
    mov     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2                      ; kv_dim * 4
    ALLOC_BUF CTX_BUF_K, rax
    ALLOC_BUF CTX_BUF_V, rax

    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_ATT_OUT, rax

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; n_heads * max_seq * 4 (private per-head scores)
    ALLOC_BUF CTX_BUF_ATT_SCR, rax

    ; Place buf_gate and buf_up CONTIGUOUSLY so gate+up execute in ONE fused matmul!
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2                      ; hidden_dim * 4
    ALLOC_BUF CTX_BUF_GATE, rax
    ALLOC_BUF CTX_BUF_UP, rax

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab_size * 4
    ALLOC_BUF CTX_BUF_LOGITS, rax
    ALLOC_BUF CTX_BUF_PROBS, rax

    ; MoE scratch buffers
    mov     rax, [rbx + CTX_N_EXPERTS]
    test    rax, rax
    jnz     .nexp_nz
    mov     rax, 1
.nexp_nz:
    shl     rax, 2
    ALLOC_BUF CTX_BUF_ROUTER, rax

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_MOE_OUT, rax
    ALLOC_BUF CTX_BUF_EXP_OUT, rax

    mov     rax, [rbx + CTX_TOP_K]
    test    rax, rax
    jnz     .topk_nz
    mov     rax, 1
.topk_nz:
    shl     rax, 2
    ALLOC_BUF CTX_BUF_TOPK_IDS, rax
    ALLOC_BUF CTX_BUF_TOPK_W, rax

    ; Activation Q8_0 buffers: max_K = max(CTX_DIM, CTX_Q_DIM, CTX_HIDDEN_DIM, CTX_LIN_VAL_DIM, CTX_SHARED_HID_DIM)
    mov     rax, [rbx + CTX_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .kmax_chk_hid
    mov     rax, [rbx + CTX_Q_DIM]
.kmax_chk_hid:
    cmp     rax, [rbx + CTX_HIDDEN_DIM]
    jae     .kmax_chk_vdim
    mov     rax, [rbx + CTX_HIDDEN_DIM]
.kmax_chk_vdim:
    cmp     rax, [rbx + CTX_LIN_VAL_DIM]
    jae     .kmax_chk_shid
    mov     rax, [rbx + CTX_LIN_VAL_DIM]
.kmax_chk_shid:
    cmp     rax, [rbx + CTX_SHARED_HID_DIM]
    jae     .kmax_ok
    mov     rax, [rbx + CTX_SHARED_HID_DIM]
.kmax_ok:
    ALLOC_BUF CTX_BUF_XQ, rax           ; max_K int8
    mov     rcx, rax
    shr     rcx, 3                      ; (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, rcx

    ; RoPE buffers: inv_freq (rotary_dim/2 * 8), cos (rotary_dim/2 * 4), sin (rotary_dim/2 * 4)
    mov     rax, [rbx + CTX_ROTARY_DIM]
    shl     rax, 2                      ; (rotary_dim/2) * 8 = rotary_dim * 4
    ALLOC_BUF CTX_BUF_INV_FREQ, rax
    shr     rax, 1                      ; (rotary_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, rax
    ALLOC_BUF CTX_BUF_SIN, rax

    ; Prompt & gen token buffers
    ALLOC_BUF CTX_BUF_PROMPT, MAX_PROMPT_TOKENS * 4
    ; Callers MUST clamp their generation count to MAX_GEN_TOKENS (the K cache follows)
    ALLOC_BUF CTX_BUF_GEN,    MAX_GEN_TOKENS * 4

    ; KV-cache: each is n_full_attn * max_seq * kv_dim * (2 if KV_FP16 else 4) bytes
    mov     rax, [rbx + CTX_N_FULL_ATTN]
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .kv_alloc_f16
    shl     rax, 2
    jmp     .kv_alloc_go
.kv_alloc_f16:
    shl     rax, 1
.kv_alloc_go:
    ALLOC_BUF CTX_BUF_K_CACHE, rax
    ALLOC_BUF CTX_BUF_V_CACHE, rax

    ; v4 DeltaNet & Shared Expert buffers
    cmp     qword [rbx + CTX_VERSION], ASMBIN_VERSION_V4
    jb      .arena_done

    mov     rax, [rbx + CTX_LIN_QKVZ_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_DN_QKVZ, rax

    mov     rax, [rbx + CTX_LIN_N_V_HEADS]
    shl     rax, 3                      ; 2 * n_v_heads * 4
    ALLOC_BUF CTX_BUF_DN_BA, rax

    mov     rax, [rbx + CTX_LIN_N_V_HEADS]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_DN_BETA, rax
    ALLOC_BUF CTX_BUF_DN_DECAY, rax

    mov     rax, [rbx + CTX_LIN_VAL_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_DN_OUT, rax

    mov     rax, [rbx + CTX_N_LINEAR_ATTN]
    imul    rax, [rbx + CTX_DN_CONV_LAYER_BYTES]
    ALLOC_BUF CTX_BUF_DN_CONV_STATE, rax

    mov     rax, [rbx + CTX_N_LINEAR_ATTN]
    imul    rax, [rbx + CTX_DN_REC_LAYER_BYTES]
    ALLOC_BUF CTX_BUF_DN_REC_STATE, rax

    mov     rax, [rbx + CTX_SHARED_HID_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_SHARED_GATE, rax
    ALLOC_BUF CTX_BUF_SHARED_UP, rax

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_SHARED_OUT, rax

    mov     rax, [rbx + CTX_N_LAYERS]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_LAYER_FULL_IDX, rax
    ALLOC_BUF CTX_BUF_LAYER_LIN_IDX, rax

.arena_done:
    ALIGN64 rbp
    mov     [rbx + CTX_ARENA_SIZE], rbp

    ; Allocate arena via anonymous mmap
    mov     rdi, rbp
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    ; Relocate all 25 base CTX_BUF_* offsets -> absolute pointers
    lea     rcx, [rbx + CTX_BUF_X]
    mov     edx, 25
.reloc_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp

    cmp     qword [rbx + CTX_VERSION], ASMBIN_VERSION_V4
    jb      .skip_v4_reloc
    ; Relocate 13 v4 CTX_BUF_* offsets (ATTN_GATE .. LAYER_LIN_IDX)
    lea     rcx, [rbx + CTX_BUF_ATTN_GATE]
    mov     edx, 13
.reloc_v4_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_v4_lp

    ; Build layer -> full_attn_idx and layer -> linear_attn_idx tables
    mov     rsi, [rbx + CTX_LAYER_TYPES_PTR]
    mov     rdi, [rbx + CTX_BUF_LAYER_FULL_IDX]
    mov     r8,  [rbx + CTX_BUF_LAYER_LIN_IDX]
    mov     rcx, [rbx + CTX_N_LAYERS]
    xor     r9d, r9d                    ; full_cnt
    xor     r10d, r10d                  ; lin_cnt
    xor     edx, edx
.map_lidx_lp:
    cmp     rdx, rcx
    jae     .skip_v4_reloc
    movzx   eax, byte [rsi + rdx]
    cmp     eax, LAYER_TYPE_FULL_ATTN
    je      .map_full
    mov     dword [rdi + rdx*4], -1
    mov     dword [r8  + rdx*4], r10d
    inc     r10d
    jmp     .map_lidx_next
.map_full:
    mov     dword [rdi + rdx*4], r9d
    mov     dword [r8  + rdx*4], -1
    inc     r9d
.map_lidx_next:
    inc     rdx
    jmp     .map_lidx_lp

.skip_v4_reloc:
    ; Precompute exact FP64 RoPE inverse frequencies (using CTX_ROTARY_DIM)
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_ROTARY_DIM]
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    call    model_reset_state

    xor     eax, eax                    ; success!
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -4
    jmp     .ret
.err_hdr_msg:
    mov     [rel g_model_err], rdi
.err_bad_hdr:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -3
    jmp     .ret
%ifndef BARE_METAL
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
.err:
    mov     rax, -1
%endif
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void model_free(void)
; Unmaps arena and .asmbin file cleanly.
; ----------------------------------------------------------------------------
model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_model
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
.unmap_model:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void model_reset_state(void)
; Zeroes all DeltaNet conv_state and recurrent_state buffers (v4 models).
; Safe no-op for v1/v2/v3 models.
; ----------------------------------------------------------------------------
model_reset_state:
    lea     rax, [rel g_ctx]
    cmp     qword [rax + CTX_VERSION], ASMBIN_VERSION_V4
    jb      .ret
    mov     rcx, [rax + CTX_N_LINEAR_ATTN]
    test    rcx, rcx
    jz      .ret

    vxorps  ymm0, ymm0, ymm0

    ; Zero conv_state
    mov     rdx, rcx
    imul    rdx, [rax + CTX_DN_CONV_LAYER_BYTES]
    mov     rdi, [rax + CTX_BUF_DN_CONV_STATE]
    xor     r8d, r8d
.z_conv32:
    lea     r9, [r8 + 32]
    cmp     r9, rdx
    ja      .z_conv4
    vmovups [rdi + r8], ymm0
    add     r8, 32
    jmp     .z_conv32
.z_conv4:
    cmp     r8, rdx
    jae     .z_rec_init
    mov     dword [rdi + r8], 0
    add     r8, 4
    jmp     .z_conv4

.z_rec_init:
    mov     rdx, rcx
    imul    rdx, [rax + CTX_DN_REC_LAYER_BYTES]
    mov     rdi, [rax + CTX_BUF_DN_REC_STATE]
    xor     r8d, r8d
.z_rec32:
    lea     r9, [r8 + 32]
    cmp     r9, rdx
    ja      .z_rec4
    vmovups [rdi + r8], ymm0
    add     r8, 32
    jmp     .z_rec32
.z_rec4:
    cmp     r8, rdx
    jae     .ret
    mov     dword [rdi + r8], 0
    add     r8, 4
    jmp     .z_rec4

.ret:
    ret

; ----------------------------------------------------------------------------
; uint64 calc_row_stride(uint64 K, uint64 flags, uint32 scale_shift)
; rdi = K, rsi = flags, edx = scale_shift -> rax = row_stride in bytes
; ----------------------------------------------------------------------------
calc_row_stride:
    test    rsi, HDR_FLAG_Q4_0
    jnz     .q4
    mov     ecx, edx
    mov     rax, rdi
    shr     rax, cl
    add     rax, rdi
    ret
.q4:
    mov     rax, rdi
    shr     rax, 1
    mov     rcx, rdi
    shr     rcx, 4
    add     rax, rcx
    ret

; ----------------------------------------------------------------------------
; void tp_matmul_w(const void *W, const float *x, float *out, uint64 M, uint64 K)
; Dispatches to tp_matmul_q4_0 when HDR_FLAG_Q4_0 is set, else tp_matmul_q8_0.
; ----------------------------------------------------------------------------
tp_matmul_w:
    test    qword [rel g_ctx + CTX_FLAGS], HDR_FLAG_Q4_0
    jnz     .q4
    jmp     tp_matmul_q8_0
.q4:
    jmp     tp_matmul_q4_0

; ----------------------------------------------------------------------------
; void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits (0 during non-final prefill)
; ----------------------------------------------------------------------------
transformer_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Reserve 168 bytes of stack locals (6 pushes=48 + 168 + 8(ret)=224 -> 16B aligned!)
    sub     rsp, 168
    ; Stack locals:
    ;   [rsp + 0]  = pos
    ;   [rsp + 8]  = compute_logits
    ;   [rsp + 16] = layer_idx l
    ;   [rsp + 24] = p_in_norm
    ;   [rsp + 32] = p_q_norm (full) / p_dn_norm (deltanet)
    ;   [rsp + 40] = p_k_norm (full) / p_a_log (deltanet)
    ;   [rsp + 48] = p_post_norm
    ;   [rsp + 56] = p_q_proj (full) / p_dt_bias (deltanet)
    ;   [rsp + 64] = p_k_proj (full) / p_conv1d (deltanet)
    ;   [rsp + 72] = p_v_proj (full) / p_in_proj_ba (deltanet)
    ;   [rsp + 80] = p_o_proj (full) / p_in_proj_qkvz (deltanet)
    ;   [rsp + 88] = p_gate_proj / router_w
    ;   [rsp + 96] = p_up_proj / experts_base
    ;   [rsp + 104]= p_down_proj / p_out_proj (deltanet)
    ;   [rsp + 112]= att_scale (float32)
    ;   [rsp + 116]= gqa_ratio (uint32)
    ;   [rsp + 120]= layer_kv_base_bytes
    ;   [rsp + 128]= p_shared_gate_scalar
    ;   [rsp + 136]= p_shared_gate_proj
    ;   [rsp + 144]= p_shared_down_proj

    mov     [rsp + 0], rsi              ; pos
    mov     [rsp + 8], rdx              ; compute_logits
    lea     rbx, [rel g_ctx]

    ; Precompute att_scale = 1.0f / sqrt(head_dim) and gqa_ratio = n_heads / n_kv_heads
    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 112], xmm1

    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 116], eax

    ; 1. Embedding lookup: dequantize row token_id of embed_tokens into buf_x
    mov     rax, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_FLAGS]
    test    r8, HDR_FLAG_Q4_0
    jz      .emb_q8
    test    r8, HDR_FLAG_EMB_Q8
    jnz     .emb_q8
    ; Q4_0 embedding: row_stride = (dim >> 1) + (dim >> 4)
    mov     rdx, rax
    shr     rdx, 1
    mov     rcx, rax
    shr     rcx, 4
    add     rdx, rcx
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax                    ; dim
    call    dequant_row_q4_0
    jmp     .emb_done
.emb_q8:
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    add     rdx, rax                    ; emb_row_stride = dim + (dim >> scale_shift)
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax                    ; dim
    call    dequant_row_q8_0
.emb_done:

    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all full-attn layers!)
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_ROTARY_DIM]
    shr     rcx, 1                      ; half_rot
    mov     r8,  [rsp + 0]              ; pos
    call    compute_rope_cs

    ; 3. Transformer Layer Loop (l = 0 .. n_layers - 1)
    mov     qword [rsp + 16], 0

.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

    cmp     qword [rbx + CTX_VERSION], ASMBIN_VERSION_V4
    jae     .parse_v4_layer

    ; Compute tensor pointers for layer l (v1/v2 or v3 dense / v3 MoE)
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]

    mov     [rsp + 24], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 32], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 48], rax             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    mov     r12, [rbx + CTX_ROW_STRIDE_DIM]

    ALIGN64 rax
    mov     [rsp + 56], rax             ; q_proj [q_dim, dim]
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r12
    add     rax, rcx

    cmp     qword [rbx + CTX_VERSION], ASMBIN_VERSION_V3
    jae     .v3_kv_noalign
    ALIGN64 rax
.v3_kv_noalign:
    mov     [rsp + 64], rax             ; k_proj [kv_dim, dim]
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r12
    add     rax, rcx

    cmp     qword [rbx + CTX_VERSION], ASMBIN_VERSION_V3
    jae     .v3_v_noalign
    ALIGN64 rax
.v3_v_noalign:
    mov     [rsp + 72], rax             ; v_proj [kv_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 80], rax             ; o_proj [dim, q_dim]
    mov     r13, [rbx + CTX_ROW_STRIDE_QDIM]
    imul    r13, [rbx + CTX_DIM]
    add     rax, r13

    test    qword [rbx + CTX_FLAGS], HDR_FLAG_MOE
    jnz     .parse_moe_layer

    ALIGN64 rax
    mov     [rsp + 88], rax             ; gate_proj [hidden_dim, dim]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r12
    add     rax, rcx

    cmp     qword [rbx + CTX_VERSION], ASMBIN_VERSION_V3
    jae     .v3_up_noalign
    ALIGN64 rax
.v3_up_noalign:
    mov     [rsp + 96], rax             ; up_proj [hidden_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 104], rax            ; down_proj [dim, hidden_dim]
    jmp     .layer_ptrs_ready

.parse_moe_layer:
    ALIGN64 rax
    mov     [rsp + 88], rax             ; router_w [n_experts, dim] (FP32)
    mov     rcx, [rbx + CTX_N_EXPERTS]
    imul    rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    test    qword [rbx + CTX_FLAGS], HDR_FLAG_SHARED_EXPERT
    jz      .moe_no_shared
    ALIGN64 rax
    mov     [rsp + 128], rax            ; shared_expert_gate [dim] (FP32)
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 136], rax            ; shared_expert.gate_proj (+ contiguous up_proj)
    mov     rcx, [rbx + CTX_SHARED_HID_DIM]
    shl     rcx, 1
    imul    rcx, [rbx + CTX_ROW_STRIDE_DIM]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 144], rax            ; shared_expert.down_proj
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, [rbx + CTX_ROW_STRIDE_SHID]
    add     rax, rcx

.moe_no_shared:
    ALIGN64 rax
    mov     [rsp + 96], rax             ; experts_base
    jmp     .layer_ptrs_ready

.parse_v4_layer:
    ; lbase = mmap_base + layer_offsets[l]
    mov     rdx, [rbx + CTX_LAYER_OFFSETS_PTR]
    mov     rax, [rdx + rax*8]
    add     rax, [rbx + CTX_MMAP_BASE]

    mov     rsi, [rbx + CTX_LAYER_TYPES_PTR]
    mov     rcx, [rsp + 16]
    movzx   edx, byte [rsi + rcx]
    cmp     edx, LAYER_TYPE_FULL_ATTN
    je      .parse_v4_full

    ; --- v4 Gated DeltaNet layer (layer_types[l] == 0) ---
    mov     [rsp + 24], rax             ; input_layernorm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 48], rax             ; post_attention_layernorm
    add     rax, rcx
    mov     [rsp + 32], rax             ; linear_attn.norm (f32[v_dim], verbatim!)
    mov     rcx, [rbx + CTX_LIN_V_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; linear_attn.A_log
    mov     rcx, [rbx + CTX_LIN_N_V_HEADS]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 56], rax             ; linear_attn.dt_bias
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 64], rax             ; linear_attn.conv1d [conv_k, conv_dim]
    mov     rcx, [rbx + CTX_LIN_CONV_KERNEL]
    imul    rcx, [rbx + CTX_LIN_CONV_DIM]
    shl     rcx, 2
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 72], rax             ; linear_attn.in_proj_ba [2*n_v_heads, dim]
    mov     rcx, [rbx + CTX_LIN_N_V_HEADS]
    shl     rcx, 1
    mov     rdx, [rbx + CTX_IN_PROJ_BA_QUANT]
    cmp     edx, 1
    je      .ba_stride_q8
    cmp     edx, 2
    je      .ba_stride_q4
    mov     r8, [rbx + CTX_DIM]
    shl     r8, 2
    jmp     .ba_stride_done
.ba_stride_q8:
    mov     r8, [rbx + CTX_DIM]
    mov     rdx, r8
    push    rcx
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    shr     rdx, cl
    pop     rcx
    add     r8, rdx
    jmp     .ba_stride_done
.ba_stride_q4:
    mov     r8, [rbx + CTX_DIM]
    mov     rdx, r8
    shr     r8, 1
    shr     rdx, 4
    add     r8, rdx
.ba_stride_done:
    imul    rcx, r8
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 80], rax             ; linear_attn.in_proj_qkvz [qkvz_dim, dim]
    mov     rcx, [rbx + CTX_LIN_QKVZ_DIM]
    imul    rcx, [rbx + CTX_ROW_STRIDE_DIM]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 104], rax            ; linear_attn.out_proj [dim, val_dim]
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, [rbx + CTX_ROW_STRIDE_VAL_DIM]
    add     rax, rcx

    ; Parse MoE tail into [rsp + 88], [rsp + 128..144], [rsp + 96]
    ALIGN64 rax
    mov     [rsp + 88], rax
    mov     rcx, [rbx + CTX_N_EXPERTS]
    imul    rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    test    qword [rbx + CTX_FLAGS], HDR_FLAG_SHARED_EXPERT
    jz      .dn_no_shared
    ALIGN64 rax
    mov     [rsp + 128], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 136], rax
    mov     rcx, [rbx + CTX_SHARED_HID_DIM]
    shl     rcx, 1
    imul    rcx, [rbx + CTX_ROW_STRIDE_DIM]
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 144], rax
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, [rbx + CTX_ROW_STRIDE_SHID]
    add     rax, rcx
.dn_no_shared:
    ALIGN64 rax
    mov     [rsp + 96], rax

    ; === Execute Gated DeltaNet Layer ===
    ; 1. Input RMSNorm
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 24]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    ; 2. in_proj_qkvz -> buf_dn_qkvz [Q | K | V | Z]
    mov     rdi, [rsp + 80]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_DN_QKVZ]
    mov     rcx, [rbx + CTX_LIN_QKVZ_DIM]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_w

    ; 3. in_proj_ba -> buf_dn_ba [B | A]
    mov     rdi, [rsp + 72]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_DN_BA]
    mov     rcx, [rbx + CTX_LIN_N_V_HEADS]
    add     rcx, rcx
    mov     r8,  [rbx + CTX_DIM]
    mov     rax, [rbx + CTX_IN_PROJ_BA_QUANT]
    cmp     eax, 1
    je      .dn_ba_q8
    cmp     eax, 2
    je      .dn_ba_q4
    call    tp_matmul_f32
    jmp     .dn_ba_done
.dn_ba_q8:
    call    tp_matmul_q8_0
    jmp     .dn_ba_done
.dn_ba_q4:
    call    tp_matmul_q4_0
.dn_ba_done:

    ; 4. Causal depthwise conv1d + SiLU on [Q | K | V] (first conv_dim floats)
    mov     rax, [rsp + 16]
    mov     rcx, [rbx + CTX_BUF_LAYER_LIN_IDX]
    mov     r12d, [rcx + rax*4]         ; lin_idx
    mov     rsi, r12
    imul    rsi, [rbx + CTX_DN_CONV_LAYER_BYTES]
    add     rsi, [rbx + CTX_BUF_DN_CONV_STATE]
    mov     rdi, [rbx + CTX_BUF_DN_QKVZ]
    mov     rdx, [rsp + 64]             ; conv1d weight
    mov     rcx, [rbx + CTX_LIN_CONV_DIM]
    mov     r8,  [rbx + CTX_LIN_CONV_KERNEL]
    call    deltanet_conv1d_silu

    ; 5. Decay alpha & update gate beta
    mov     rdi, [rbx + CTX_BUF_DN_BETA]
    mov     rsi, [rbx + CTX_BUF_DN_DECAY]
    mov     rdx, [rbx + CTX_BUF_DN_BA]
    mov     rcx, [rsp + 40]             ; A_log
    mov     r8,  [rsp + 56]             ; dt_bias
    mov     r9,  [rbx + CTX_LIN_N_V_HEADS]
    call    deltanet_prep_gates

    ; 6. L2-normalize Q (with 1/sqrt(k_dim)) and K (with 1.0)
    mov     rax, [rbx + CTX_LIN_K_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm0, xmm1, xmm0            ; 1 / sqrt(k_dim)
    mov     rdi, [rbx + CTX_BUF_DN_QKVZ]
    mov     rsi, [rbx + CTX_LIN_N_K_HEADS]
    mov     rdx, rax
    call    deltanet_l2norm_heads

    mov     rdi, [rbx + CTX_LIN_KEY_DIM]
    shl     rdi, 2
    add     rdi, [rbx + CTX_BUF_DN_QKVZ]
    mov     rsi, [rbx + CTX_LIN_N_K_HEADS]
    mov     rdx, [rbx + CTX_LIN_K_HEAD_DIM]
    vmovss  xmm0, [rel t_one]
    call    deltanet_l2norm_heads

    ; 7. Parallel DeltaNet recurrent state update + readout across n_v_heads
    mov     rdi, r12
    imul    rdi, [rbx + CTX_DN_REC_LAYER_BYTES]
    add     rdi, [rbx + CTX_BUF_DN_REC_STATE]
    xor     esi, esi
    xor     edx, edx
    mov     rcx, [rbx + CTX_LIN_N_V_HEADS]
    call    tp_deltanet

    ; 8. RMSNormGated(o, z, linear_attn.norm) -> buf_dn_out
    mov     rdi, [rbx + CTX_BUF_DN_OUT]
    mov     rsi, [rbx + CTX_LIN_CONV_DIM]
    shl     rsi, 2
    add     rsi, [rbx + CTX_BUF_DN_QKVZ] ; Z starts right after conv_dim!
    mov     rdx, [rsp + 32]             ; linear_attn.norm (verbatim)
    mov     rcx, [rbx + CTX_LIN_N_V_HEADS]
    mov     r8,  [rbx + CTX_LIN_V_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_gated

    ; 9. out_proj + residual add
    mov     rdi, [rsp + 104]            ; linear_attn.out_proj
    mov     rsi, [rbx + CTX_BUF_DN_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_LIN_VAL_DIM]
    call    tp_matmul_w

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    jmp     .post_attn_mlp

.parse_v4_full:
    ; --- v4 Gated Full Attention layer (layer_types[l] == 1) ---
    mov     [rsp + 24], rax             ; input_layernorm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 32], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 48], rax             ; post_attention_layernorm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    mov     r12, [rbx + CTX_ROW_STRIDE_DIM]
    ALIGN64 rax
    mov     [rsp + 56], rax             ; q_proj ([2*q_dim, dim] when ATTN_GATE)
    mov     rcx, [rbx + CTX_Q_DIM]
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_ATTN_GATE
    jz      .v4_q_single
    add     rcx, rcx
.v4_q_single:
    imul    rcx, r12
    add     rax, rcx
    mov     [rsp + 64], rax             ; k_proj
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r12
    add     rax, rcx
    mov     [rsp + 72], rax             ; v_proj
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 80], rax             ; o_proj
    mov     r13, [rbx + CTX_ROW_STRIDE_QDIM]
    imul    r13, [rbx + CTX_DIM]
    add     rax, r13
    jmp     .parse_moe_layer

.layer_ptrs_ready:
    ; --- 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm) ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 24]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    ; --- 3b. Fused Q + [Gate] + K + V projection in ONE parallel matmul ---
    mov     rdi, [rsp + 56]             ; q_proj (contiguous with k_proj, v_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with [buf_attn_gate], buf_k, buf_v)
    mov     rcx, [rbx + CTX_Q_DIM]
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_ATTN_GATE
    jz      .qkv_no_gate
    add     rcx, rcx
.qkv_no_gate:
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]     ; M = [2*]q_dim + 2*kv_dim
    mov     r8,  [rbx + CTX_DIM]        ; K = dim
    call    tp_matmul_w

    ; --- 3c. Qwen3 QK-Norm (RMSNorm per head over head_dim, in-place) ---
    mov     r12, [rbx + CTX_BUF_Q]
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
.qnorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 32]             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .qnorm_lp

    mov     r12, [rbx + CTX_BUF_K]
    mov     r13, [rbx + CTX_N_KV_HEADS]
.knorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 40]             ; k_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .knorm_lp

    ; --- 3d. Split-half Partial RoPE on Q and K ---
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    mov     r9,  [rbx + CTX_ROTARY_DIM]
    call    rope_apply_partial_avx2

    mov     rdi, [rbx + CTX_BUF_K]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    mov     r9,  [rbx + CTX_ROTARY_DIM]
    call    rope_apply_partial_avx2

    ; --- 3e. Store K, V at contiguous cache[full_idx, kv_h, pos, head_dim] ---
    mov     rax, [rsp + 16]             ; l
    cmp     qword [rbx + CTX_VERSION], ASMBIN_VERSION_V4
    jb      .kv_idx_ok
    mov     rcx, [rbx + CTX_BUF_LAYER_FULL_IDX]
    mov     eax, [rcx + rax*4]          ; full_idx
.kv_idx_ok:
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .kv_base_f16
    shl     rax, 2
    jmp     .kv_base_ok
.kv_base_f16:
    shl     rax, 1
.kv_base_ok:
    mov     [rsp + 120], rax

%if FAST_Q8
    ; Head-major contiguous KV layout: cache[l, kv_h, pos, head_dim]
    ; Eliminates 4KB L1D set aliasing & TLB thrashing across timesteps!
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; src head_bytes (FP32)
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .kv_store_f16

    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; kv_head_stride = max_seq * head_bytes
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, r14                    ; pos_off = pos * head_bytes
    add     rax, rcx                    ; layer_kv_base + pos_off

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kv_head_lp:
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, r14
    jae     .kv_head_next
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_copy_lp
.kv_head_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head_lp
    jmp     .kv_store_done

.kv_store_f16:
    mov     r10, [rbx + CTX_HEAD_DIM]
    shl     r10, 1                      ; dst head_bytes (FP16)
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r10                    ; kv_head_stride = max_seq * head_dim * 2
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, r10                    ; pos_off = pos * head_dim * 2
    add     rax, rcx

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kv_head_lp_f16:
    xor     r9d, r9d                    ; src offset (FP32, +32)
    xor     r11d, r11d                  ; dst offset (FP16, +16)
.kv_copy_lp_f16:
    cmp     r9, r14
    jae     .kv_head_next_f16
    vmovups   ymm0, [rsi + r9]
    vmovups   ymm1, [r8 + r9]
    vcvtps2ph [rdi + r11], ymm0, 0x04
    vcvtps2ph [rdx + r11], ymm1, 0x04
    add     r9, 32
    add     r11, 16
    jmp     .kv_copy_lp_f16
.kv_head_next_f16:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head_lp_f16

.kv_store_done:
    ; --- 3f. Parallel GQA Attention over heads h = 0 .. n_heads - 1 ---
    mov     rdi, [rsp + 120]            ; layer_kv_base
    mov     rsi, [rsp + 0]              ; pos
    mov     edx, [rsp + 116]            ; gqa_ratio (upper 32 bits)
    shl     rdx, 32
    mov     eax, [rsp + 112]            ; att_scale float32 bits (lower 32 bits)
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    call    tp_gqa_attn
%else
    ; Legacy layout: cache[l, pos, kv_h, head_dim]
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, [rbx + CTX_KV_DIM]
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .kv_leg_f16_off
    shl     rcx, 2
    add     rax, rcx                    ; total byte offset into k_cache / v_cache

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     r8,  [rbx + CTX_BUF_V]
    mov     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2                      ; kv_bytes
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, rcx
    jae     .kv_copy_done
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_copy_lp

.kv_leg_f16_off:
    shl     rcx, 1
    add     rax, rcx

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     r8,  [rbx + CTX_BUF_V]
    mov     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2                      ; src kv_bytes (FP32)
    xor     r9d, r9d
    xor     r11d, r11d
.kv_copy_lp_f16:
    cmp     r9, rcx
    jae     .kv_copy_done
    vmovups   ymm0, [rsi + r9]
    vmovups   ymm1, [r8 + r9]
    vcvtps2ph [rdi + r11], ymm0, 0x04
    vcvtps2ph [rdx + r11], ymm1, 0x04
    add     r9, 32
    add     r11, 16
    jmp     .kv_copy_lp_f16

.kv_copy_done:
    ; --- 3f. GQA Attention over all heads h = 0 .. n_heads - 1 ---
    xor     r12d, r12d                  ; h = 0
.head_lp:
    cmp     r12, [rbx + CTX_N_HEADS]
    jae     .att_done

    ; kv_h = h / gqa_ratio
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 116]           ; eax = kv_h
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     rbp, [rbx + CTX_KV_DIM]
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .leg_hd_f16
    shl     rax, 2                      ; kv_h_bytes = kv_h * head_dim * 4
    shl     rbp, 2                      ; step per timestep t = kv_dim * 4
    jmp     .leg_hd_ok
.leg_hd_f16:
    shl     rax, 1                      ; kv_h_bytes = kv_h * head_dim * 2
    shl     rbp, 1                      ; step per timestep t = kv_dim * 2
.leg_hd_ok:
    mov     r13, rax                    ; r13 = kv_h_bytes

    ; q_head = buf_q + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; r14 = q_head

    ; Compute attention scores[0..pos]: dot(q_head, k_cache[l, t, kv_h]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, [rsp + 120]            ; layer_k_base
    add     r15, r13                    ; k_ptr for t = 0

    xor     ecx, ecx                    ; t = 0
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .score_lp_f16
.score_lp:
    cmp     rcx, [rsp + 0]
    ja      .scores_done
    push    rcx
    push    r11                         ; 2 pushes -> 16B aligned
    mov     rdi, r14                    ; q_head
    mov     rsi, r15                    ; k_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2                ; xmm0 = dot
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 112]     ; * att_scale
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .score_lp

.score_lp_f16:
    cmp     rcx, [rsp + 0]
    ja      .scores_done
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_f16_avx2
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 112]
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .score_lp_f16

.scores_done:
    ; Softmax scores[0..pos] (length = pos + 1)
    mov     rdi, [rbx + CTX_BUF_ATT_SCR]
    mov     rsi, [rsp + 0]
    inc     rsi
    call    softmax_avx2

    ; Zero att_head = buf_att_out + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax                    ; r14 = att_head

    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.zero_att:
    cmp     rax, rcx
    jae     .val_accum
    vmovups [r14 + rax], ymm0
    add     rax, 32
    jmp     .zero_att

.val_accum:
    ; Weighted sum of V vectors: att_head += probs[t] * v_cache[l, t, kv_h]
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, [rsp + 120]
    add     r15, r13                    ; v_ptr for t = 0
    xor     ecx, ecx
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .val_lp_f16
.val_lp:
    cmp     rcx, [rsp + 0]
    ja      .head_next
    vmovss  xmm0, [r11 + rcx*4]         ; prob[t]
    push    rcx
    push    r11
    mov     rdi, r14                    ; att_head
    mov     rsi, r15                    ; v_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .val_lp

.val_lp_f16:
    cmp     rcx, [rsp + 0]
    ja      .head_next
    vmovss  xmm0, [r11 + rcx*4]         ; prob[t]
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_f16_avx2
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .val_lp_f16

.head_next:
    inc     r12
    jmp     .head_lp
%endif

.att_done:
    ; --- 3g. Optional Sigmoid Output Gate (Qwen3-Next): att_out *= sigmoid(attn_gate) ---
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_ATTN_GATE
    jz      .skip_attn_gate
    mov     rdi, [rbx + CTX_BUF_ATT_OUT]
    mov     rsi, [rbx + CTX_BUF_ATTN_GATE]
    mov     rdx, [rbx + CTX_Q_DIM]
    call    vec_mul_sigmoid_avx2
.skip_attn_gate:
    ; --- 3h. Output projection + residual: buf_x += o_proj @ buf_att_out ---
    mov     rdi, [rsp + 80]             ; o_proj
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_Q_DIM]
    call    tp_matmul_w

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

.post_attn_mlp:
    ; --- 3i. Post-attention RMSNorm + Dense SwiGLU or MoE (+ Shared Expert) + residual ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 48]             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    test    qword [rbx + CTX_FLAGS], HDR_FLAG_MOE
    jnz     .mlp_moe

    ; Dense SwiGLU: fused gate_proj + up_proj in ONE parallel matmul
    mov     rdi, [rsp + 88]             ; gate_proj (contiguous with up_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]   ; buf_gate (contiguous with buf_up)
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx                    ; M = 2 * hidden_dim
    mov     r8,  [rbx + CTX_DIM]        ; K = dim
    call    tp_matmul_w

    ; SwiGLU: buf_gate = silu(buf_gate) * buf_up
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2

    ; down_proj + residual
    mov     rdi, [rsp + 104]            ; down_proj
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    call    tp_matmul_w

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    jmp     .mlp_done

.mlp_moe:
    ; 1. Router logits: buf_router = router_w @ buf_xb
    mov     rdi, [rsp + 88]             ; router_w [n_experts, dim] FP32
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_ROUTER]
    mov     rcx, [rbx + CTX_N_EXPERTS]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_f32

    ; 2. Softmax router probabilities
    mov     rdi, [rbx + CTX_BUF_ROUTER]
    mov     rsi, [rbx + CTX_N_EXPERTS]
    call    softmax_avx2

    ; 3. Top-K expert selection (+ optional renormalization)
    mov     rdi, [rbx + CTX_BUF_ROUTER]
    mov     rsi, [rbx + CTX_N_EXPERTS]
    mov     rdx, [rbx + CTX_TOP_K]
    mov     rcx, [rbx + CTX_BUF_TOPK_IDS]
    mov     r8,  [rbx + CTX_BUF_TOPK_W]
    xor     r9d, r9d
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_NORM_TOPK_PROB
    setnz   r9b
    call    moe_topk_select

    ; 4. Zero buf_moe_out
    mov     rdi, [rbx + CTX_BUF_MOE_OUT]
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.zero_moe:
    cmp     rax, rcx
    jae     .moe_loop_init
    vmovups [rdi + rax], ymm0
    add     rax, 32
    jmp     .zero_moe

.moe_loop_init:
    xor     r12d, r12d                  ; j = 0
.moe_exp_lp:
    cmp     r12, [rbx + CTX_TOP_K]
    jae     .moe_add_res

    mov     rax, [rbx + CTX_BUF_TOPK_IDS]
    mov     eax, [rax + r12*4]          ; exp_id (zero-extended)
    imul    rax, [rbx + CTX_EXPERT_STRIDE]
    add     rax, [rsp + 96]             ; experts_base
    mov     r13, rax                    ; exp_base

    ; Fused expert gate+up -> buf_gate / buf_up
    mov     rdi, r13
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_w

    ; SwiGLU
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2

    ; Expert down_proj -> buf_exp_out (keep buf_xb intact!)
    mov     rdi, r13
    add     rdi, [rbx + CTX_EXPERT_DOWN_OFF]
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_EXP_OUT]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    call    tp_matmul_w

    ; Accumulate buf_moe_out += topk_w[j] * buf_exp_out
    mov     rdi, [rbx + CTX_BUF_MOE_OUT]
    mov     rsi, [rbx + CTX_BUF_EXP_OUT]
    mov     rdx, [rbx + CTX_DIM]
    mov     rax, [rbx + CTX_BUF_TOPK_W]
    vmovss  xmm0, [rax + r12*4]
    call    saxpy_f32_avx2

    inc     r12
    jmp     .moe_exp_lp

.moe_add_res:
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_SHARED_EXPERT
    jz      .moe_final_add

    ; Shared Expert SwiGLU: fused gate_proj + up_proj -> buf_shared_gate / buf_shared_up
    mov     rdi, [rsp + 136]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_SHARED_GATE]
    mov     rcx, [rbx + CTX_SHARED_HID_DIM]
    add     rcx, rcx
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_w

    mov     rdi, [rbx + CTX_BUF_SHARED_GATE]
    mov     rsi, [rbx + CTX_BUF_SHARED_UP]
    mov     rdx, [rbx + CTX_SHARED_HID_DIM]
    call    silu_mul_avx2

    mov     rdi, [rsp + 144]
    mov     rsi, [rbx + CTX_BUF_SHARED_GATE]
    mov     rdx, [rbx + CTX_BUF_SHARED_OUT]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_SHARED_HID_DIM]
    call    tp_matmul_w

    ; g_shared = sigmoid(dot(shared_expert_gate, buf_xb))
    mov     rdi, [rsp + 128]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    call    fast_sigmoid_scalar

    mov     rdi, [rbx + CTX_BUF_MOE_OUT]
    mov     rsi, [rbx + CTX_BUF_SHARED_OUT]
    mov     rdx, [rbx + CTX_DIM]
    call    saxpy_f32_avx2

.moe_final_add:
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_MOE_OUT]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

.mlp_done:
    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    ; 4. Final RMSNorm + LM-head projection -> buf_logits
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    mov     rdi, [rbx + CTX_LM_HEAD_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    mov     rax, [rbx + CTX_FLAGS]
    test    rax, HDR_FLAG_Q4_0
    jz      .lmh_q8
    test    rax, HDR_FLAG_LM_HEAD_Q8
    jnz     .lmh_q8
    call    tp_matmul_q4_0
    jmp     .done
.lmh_q8:
    call    tp_matmul_q8_0

.done:
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                     uint64 h0, uint64 h1)
; rdi = layer_kv_base, rsi = pos, rdx = (gqa_ratio << 32) | att_scale_bits,
; rcx = h0, r8 = h1
; Thread-safe parallel GQA attention over contiguous cache[l, kv_h, pos, hd].
; ----------------------------------------------------------------------------
gqa_attn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes(48) + 40 + ret(8) = 96 (16B aligned)
    ; [rsp + 0]  = layer_kv_base
    ; [rsp + 8]  = pos
    ; [rsp + 16] = att_scale (f32)
    ; [rsp + 20] = gqa_ratio (u32)
    ; [rsp + 24] = h1
    ; [rsp + 32] = kv_head_stride (max_seq * head_dim * 4)

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx             ; att_scale bits
    shr     rdx, 32
    mov     [rsp + 20], edx             ; gqa_ratio
    mov     [rsp + 24], r8              ; h1

    lea     rbx, [rel g_ctx]
    mov     rbp, [rbx + CTX_HEAD_DIM]
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .kv_hd_f16
    shl     rbp, 2                      ; rbp = kv_head_bytes = head_dim * 4
    jmp     .kv_hd_ok
.kv_hd_f16:
    shl     rbp, 1                      ; rbp = kv_head_bytes = head_dim * 2
.kv_hd_ok:
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, rbp
    mov     [rsp + 32], rax             ; kv_head_stride

    mov     r12, rcx                    ; h = h0
.h_lp:
    cmp     r12, [rsp + 24]
    jae     .h_done

    ; kv_h = h / gqa_ratio; r13 = layer_kv_base + kv_h * kv_head_stride
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 20]
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax

    ; q_head = buf_q + h * head_dim * 4 (Q is always FP32!)
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    imul    rax, r12
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax

    ; Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    mov     r11, r12
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR]

    ; Scores[0..pos]: dot(q_head, k_cache[l, kv_h, t]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, r13
    xor     ecx, ecx
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .sc_lp_f16
.sc_lp:
    cmp     rcx, [rsp + 8]
    ja      .sc_done
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .sc_lp

.sc_lp_f16:
    cmp     rcx, [rsp + 8]
    ja      .sc_done
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_f16_avx2
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .sc_lp_f16

.sc_done:
    push    r11
    sub     rsp, 8                      ; 16B align
    mov     rdi, r11
    mov     rsi, [rsp + 24]             ; pos (rsp+8 + 16 = rsp+24)
    inc     rsi
    call    softmax_avx2
    add     rsp, 8
    pop     r11

    ; Zero att_head = buf_att_out + h * head_dim * 4 (FP32!)
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    mov     rax, r12
    imul    rax, rcx
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.z_lp:
    cmp     rax, rcx
    jae     .v_acc
    vmovups [r14 + rax], ymm0
    add     rax, 32
    jmp     .z_lp

.v_acc:
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, r13
    xor     ecx, ecx
    test    qword [rbx + CTX_FLAGS], HDR_FLAG_KV_FP16
    jnz     .v_lp_f16
.v_lp:
    cmp     rcx, [rsp + 8]
    ja      .h_next
    vmovss  xmm0, [r11 + rcx*4]
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .v_lp

.v_lp_f16:
    cmp     rcx, [rsp + 8]
    ja      .h_next
    vmovss  xmm0, [r11 + rcx*4]
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_f16_avx2
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .v_lp_f16

.h_next:
    inc     r12
    jmp     .h_lp

.h_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; void deltanet_range(uint64 rec_state_base, uint64 arg1, uint64 arg2,
;                     uint64 h0, uint64 h1)
; rdi = rec_state_base [n_v_heads, k_dim, v_dim], rcx = h0, r8 = h1
; Thread-safe parallel Gated DeltaNet recurrent update & readout over value heads [h0, h1).
; Pure AVX1 (no AVX2-only or FMA instructions). Bit-exact across 1T..64T.
; ----------------------------------------------------------------------------
deltanet_range:
    push    rbx
    push    rbp
    mov     rbp, rsp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64
    ; Frame layout:
    ;   [rbp - 8 .. -32] = r12..r15
    ;   [rbp - 40] = rec_state_base
    ;   [rbp - 48] = h_cur
    ;   [rbp - 56] = h1
    ;   [rbp - 64] = v_bytes (v_dim * 4)
    ;   [rbp - 72] = k_dim
    ;   [rbp - 80] = mat_bytes (k_dim * v_dim * 4)
    ;   [rbp - 88] = kv_mem_ptr (32B-aligned stack scratch)
    ;   [rbp - 96] = S_h
    mov     [rbp - 40], rdi
    mov     [rbp - 48], rcx
    mov     [rbp - 56], r8

    lea     rbx, [rel g_ctx]
    mov     rax, [rbx + CTX_LIN_V_HEAD_DIM]
    shl     rax, 2
    mov     [rbp - 64], rax             ; v_bytes
    mov     rcx, [rbx + CTX_LIN_K_HEAD_DIM]
    mov     [rbp - 72], rcx             ; k_dim
    mov     rdx, rax
    imul    rdx, rcx
    mov     [rbp - 80], rdx             ; mat_bytes

    add     rax, 31
    and     rax, -32
    sub     rsp, rax
    and     rsp, -32
    mov     [rbp - 88], rsp             ; kv_mem_ptr

.h_lp:
    mov     r12, [rbp - 48]
    cmp     r12, [rbp - 56]
    jae     .done

    ; kh = (h * n_k_heads) / n_v_heads
    mov     rax, r12
    imul    rax, [rbx + CTX_LIN_N_K_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_LIN_N_V_HEADS] ; rax = kh

    mov     rcx, [rbp - 72]
    shl     rcx, 2                      ; k_bytes
    imul    rax, rcx                    ; kh * k_bytes

    mov     r14, [rbx + CTX_BUF_DN_QKVZ]
    add     r14, rax                    ; r14 = q_h
    mov     rdx, [rbx + CTX_LIN_KEY_DIM]
    shl     rdx, 2                      ; key_bytes
    lea     r15, [r14 + rdx]            ; r15 = k_h

    mov     r10, r12
    imul    r10, [rbp - 64]             ; h * v_bytes
    mov     r11, [rbx + CTX_BUF_DN_OUT]
    add     r11, r10                    ; r11 = o_h
    add     r10, [rbx + CTX_BUF_DN_QKVZ]
    lea     r10, [r10 + rdx*2]          ; r10 = v_h (2*key_bytes + h*v_bytes)

    mov     rax, r12
    imul    rax, [rbp - 80]
    add     rax, [rbp - 40]
    mov     [rbp - 96], rax             ; S_h

    mov     rax, [rbx + CTX_BUF_DN_DECAY]
    vmovss  xmm14, [rax + r12*4]
    vshufps xmm14, xmm14, xmm14, 0x00
    vinsertf128 ymm14, ymm14, xmm14, 1 ; ymm14 = alpha_h

    mov     rax, [rbx + CTX_BUF_DN_BETA]
    vmovss  xmm15, [rax + r12*4]
    vshufps xmm15, xmm15, xmm15, 0x00
    vinsertf128 ymm15, ymm15, xmm15, 1 ; ymm15 = beta_h

    mov     r8, [rbp - 88]              ; kv_mem
    mov     r9, [rbp - 64]              ; v_bytes

    ; Zero kv_mem[0..v_dim-1]
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.zk8:
    lea     rdx, [rax + 32]
    cmp     rdx, r9
    ja      .zk4
    vmovups [r8 + rax], ymm0
    add     rax, 32
    jmp     .zk8
.zk4:
    cmp     rax, r9
    jae     .pass_a_init
    mov     dword [r8 + rax], 0
    add     rax, 4
    jmp     .zk4

    ; Pass A: S_h = S_h * alpha_h; kv_mem[j] += S_h[i,j] * k_h[i]
.pass_a_init:
    mov     rsi, [rbp - 96]             ; S_h row ptr
    xor     ecx, ecx                    ; i = 0
    mov     r13, [rbp - 72]             ; k_dim
.pa_i:
    cmp     rcx, r13
    jae     .delta_init
    vmovss  xmm13, [r15 + rcx*4]
    vshufps xmm13, xmm13, xmm13, 0x00
    vinsertf128 ymm13, ymm13, xmm13, 1 ; k_h[i]
    xor     eax, eax
.pa_j8:
    lea     rdx, [rax + 32]
    cmp     rdx, r9
    ja      .pa_j4
    vmovups ymm0, [rsi + rax]
    vmulps  ymm0, ymm0, ymm14
    vmovups [rsi + rax], ymm0
    vmulps  ymm1, ymm0, ymm13
    vaddps  ymm1, ymm1, [r8 + rax]
    vmovups [r8 + rax], ymm1
    add     rax, 32
    jmp     .pa_j8
.pa_j4:
    cmp     rax, r9
    jae     .pa_inext
    vmovss  xmm0, [rsi + rax]
    vmulss  xmm0, xmm0, xmm14
    vmovss  [rsi + rax], xmm0
    vmulss  xmm1, xmm0, xmm13
    vaddss  xmm1, xmm1, [r8 + rax]
    vmovss  [r8 + rax], xmm1
    add     rax, 4
    jmp     .pa_j4
.pa_inext:
    add     rsi, r9
    inc     rcx
    jmp     .pa_i

    ; Delta: kv_mem[j] = (v_h[j] - kv_mem[j]) * beta_h
.delta_init:
    xor     eax, eax
.d_j8:
    lea     rdx, [rax + 32]
    cmp     rdx, r9
    ja      .d_j4
    vmovups ymm0, [r10 + rax]
    vsubps  ymm0, ymm0, [r8 + rax]
    vmulps  ymm0, ymm0, ymm15
    vmovups [r8 + rax], ymm0
    add     rax, 32
    jmp     .d_j8
.d_j4:
    cmp     rax, r9
    jae     .zero_o
    vmovss  xmm0, [r10 + rax]
    vsubss  xmm0, xmm0, [r8 + rax]
    vmulss  xmm0, xmm0, xmm15
    vmovss  [r8 + rax], xmm0
    add     rax, 4
    jmp     .d_j4

    ; Zero o_h[0..v_dim-1]
.zero_o:
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.zo8:
    lea     rdx, [rax + 32]
    cmp     rdx, r9
    ja      .zo4
    vmovups [r11 + rax], ymm0
    add     rax, 32
    jmp     .zo8
.zo4:
    cmp     rax, r9
    jae     .pass_b_init
    mov     dword [r11 + rax], 0
    add     rax, 4
    jmp     .zo4

    ; Pass B: S_h[i,j] += k_h[i] * delta[j]; o_h[j] += S_h[i,j] * q_h[i]
.pass_b_init:
    mov     rsi, [rbp - 96]
    xor     ecx, ecx
.pb_i:
    cmp     rcx, r13
    jae     .h_next
    vmovss  xmm13, [r15 + rcx*4]
    vshufps xmm13, xmm13, xmm13, 0x00
    vinsertf128 ymm13, ymm13, xmm13, 1 ; k_h[i]
    vmovss  xmm12, [r14 + rcx*4]
    vshufps xmm12, xmm12, xmm12, 0x00
    vinsertf128 ymm12, ymm12, xmm12, 1 ; q_h[i]
    xor     eax, eax
.pb_j8:
    lea     rdx, [rax + 32]
    cmp     rdx, r9
    ja      .pb_j4
    vmovups ymm0, [rsi + rax]
    vmovups ymm1, [r8 + rax]
    vmulps  ymm1, ymm1, ymm13
    vaddps  ymm0, ymm0, ymm1
    vmovups [rsi + rax], ymm0
    vmulps  ymm2, ymm0, ymm12
    vaddps  ymm2, ymm2, [r11 + rax]
    vmovups [r11 + rax], ymm2
    add     rax, 32
    jmp     .pb_j8
.pb_j4:
    cmp     rax, r9
    jae     .pb_inext
    vmovss  xmm0, [rsi + rax]
    vmovss  xmm1, [r8 + rax]
    vmulss  xmm1, xmm1, xmm13
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rsi + rax], xmm0
    vmulss  xmm2, xmm0, xmm12
    vaddss  xmm2, xmm2, [r11 + rax]
    vmovss  [r11 + rax], xmm2
    add     rax, 4
    jmp     .pb_j4
.pb_inext:
    add     rsi, r9
    inc     rcx
    jmp     .pb_i

.h_next:
    inc     qword [rbp - 48]
    jmp     .h_lp

.done:
    lea     rsp, [rbp - 32]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 4
t_one: dd 1.0

; .asmbin header sanity checks (model_init)
hc_nz_fields:  db HDR_DIM, HDR_HIDDEN_DIM, HDR_N_LAYERS, HDR_N_HEADS
               db HDR_N_KV_HEADS, HDR_HEAD_DIM, HDR_VOCAB_SIZE, HDR_MAX_SEQ_LEN
HC_NZ_COUNT equ 8
hc_off_fields: db HDR_OFF_TOKENIZER, HDR_OFF_EMBED, HDR_OFF_LAYERS, HDR_OFF_FINAL_NORM
HC_OFF_COUNT equ 4
hc_msg_magic:  db "bad .asmbin magic or unsupported version", 0
hc_msg_size:   db "header file_size larger than the loaded file (truncated?)", 0
hc_msg_zero:   db "zero dim/layers/heads/head_dim/vocab/max_seq in header", 0
hc_msg_heads:  db "n_kv_heads must divide n_heads", 0
hc_msg_ht:     db "tokenizer hash table size does not match this build (HT_SHIFT)", 0
hc_msg_kdim:   db "model dimension exceeds MODEL_MAX_K (16384)", 0
hc_msg_off:    db "section offset/size outside the file", 0
hc_msg_tok:    db "tokenizer section offsets outside the file", 0
hc_msg_moe:    db "top_k larger than n_experts", 0
hc_msg_v4:     db "bad v4 metadata (rotary_dim, linear-attn dims or layer tables)", 0

section .bss
alignb 64
g_ctx: resb CTX_SIZE
alignb 8
g_model_err: resq 1                     ; const char* reason for last model_init header failure
