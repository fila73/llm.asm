# Qwen3-Next-80B-A3B-Instruct Mathematical & `.asmbin` v4 Binary Specification

**Target model:** `Qwen/Qwen3-Next-80B-A3B-Instruct`  
**Verified sources:**
- Official HuggingFace `transformers` implementation: `src/transformers/models/qwen3_next/modeling_qwen3_next.py` & `configuration_qwen3_next.py`
- Official checkpoint `config.json`, `generation_config.json`, `tokenizer_config.json`, `model.safetensors.index.json`, and safetensors shard headers (`model-00001-of-00041.safetensors`, `model-00003-of-00041.safetensors`, `model-00004-of-00041.safetensors`, `model-00040-of-00041.safetensors`)

This document is the single shared contract for `export_qwen3_next_q4.py`, `verify_qwen3_next_ref.py`, and `llm.asm` (`.asmbin` v4).

---

## 1. Model Hyperparameters (`config.json`)

| Parameter | Value | Notes |
|---|---:|---|
| `architectures` | `["Qwen3NextForCausalLM"]` | `model_type = "qwen3_next"` |
| `vocab_size` | `151936` | |
| `hidden_size` (`dim`) | `2048` | |
| `num_hidden_layers` (`n_layers`) | `48` | `36` Gated DeltaNet + `12` Gated Full Attention |
| `full_attention_interval` | `4` | `(layer_idx + 1) % 4 == 0` -> full attention |
| `num_attention_heads` (`n_heads`) | `16` | Full attention query heads |
| `num_key_value_heads` (`n_kv_heads`) | `2` | Full attention KV heads (`GQA` group size = `8`) |
| `head_dim` | `256` | Full attention head dim (`q_dim = 4096`, `kv_dim = 512`) |
| `partial_rotary_factor` | `0.25` | `rotary_dim = int(256 * 0.25) = 64` |
| `rope_theta` | `10000000` (`1e7`) | Standard NeoX half-split RoPE on `[0:64]` |
| `max_position_embeddings` | `262144` | |
| `rms_norm_eps` | `1e-6` | |
| `linear_num_key_heads` (`num_k_heads`) | `16` | DeltaNet key/query heads |
| `linear_key_head_dim` (`head_k_dim`) | `128` | `key_dim = 16 * 128 = 2048` |
| `linear_num_value_heads` (`num_v_heads`) | `32` | DeltaNet value/gate heads (`num_v_heads // num_k_heads = 2`) |
| `linear_value_head_dim` (`head_v_dim`) | `128` | `value_dim = 32 * 128 = 4096` |
| `linear_conv_kernel_dim` | `4` | Depthwise causal conv1d kernel (`conv_dim = 8192`) |
| `num_experts` | `512` | `decoder_sparse_step = 1`, `mlp_only_layers = []` |
| `num_experts_per_tok` (`top_k`) | `10` | |
| `norm_topk_prob` | `true` | Re-normalize top-10 probabilities to sum to `1.0` |
| `moe_intermediate_size` | `512` | Routed expert SwiGLU hidden dim |
| `shared_expert_intermediate_size` | `512` | Shared expert SwiGLU hidden dim |
| `hidden_act` | `"silu"` | |
| `tie_word_embeddings` | `false` | Separate `lm_head.weight` `[151936, 2048]` |
| `bos_token_id` | `151643` | `<\|endoftext\|>` |
| `eos_token_id` | `[151645, 151643]` | `<\|im_end\|>`, `<\|endoftext\|>` |
| `torch_dtype` | `"bfloat16"` | All checkpoint tensors stored as `BF16` |

### Layer Type Schedule (`configuration_qwen3_next.py:128-131`)

```python
layer_types = [
    "linear_attention" if bool((i + 1) % full_attention_interval) else "full_attention"
    for i in range(num_hidden_layers)
]
```

- **Gated DeltaNet (`linear_attention`, 36 layers):** `0, 1, 2, 4, 5, 6, 8, 9, 10, ..., 44, 45, 46` (`(l + 1) % 4 != 0`)
- **Gated Full Attention (`full_attention`, 12 layers):** `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47` (`(l + 1) % 4 == 0`)

---

## 2. Verified Mathematical Specification

All internal activations, norms, RoPE, softmax, and DeltaNet recurrent state arithmetic operate in **IEEE-754 `float32`**.

### 2.1 Normalization Variants (Critical Distinction!)

There are **two distinct** RMSNorm modules in `modeling_qwen3_next.py`:

1. **`Qwen3NextRMSNorm` (`modeling_qwen3_next.py:126-143`)** — **`(1.0 + weight)`**:
   Used by:
   - `model.layers.{l}.input_layernorm` (`[2048]`)
   - `model.layers.{l}.post_attention_layernorm` (`[2048]`)
   - `model.norm` (`[2048]`)
   - `model.layers.{l}.self_attn.q_norm` (`[256]`)
   - `model.layers.{l}.self_attn.k_norm` (`[256]`)

   Formula for vector $x \in \mathbb{R}^D$:
   $$\text{inv\_rms}(x) = \frac{1}{\sqrt{\frac{1}{D}\sum_{i=0}^{D-1} x_i^2 + \varepsilon}}, \qquad y_i = x_i \cdot \text{inv\_rms}(x) \cdot (1.0 + w_i)$$
   where $\varepsilon = 10^{-6}$ (`rms_norm_eps`). Weights in HF safetensors are zero-centered (`init.zeros_`).

   > **`.asmbin` v4 contract (`HDR_FLAG_RMSNORM_PREADDED = 4096`):**  
   > At export time, `export_qwen3_next_q4.py` pre-computes `w_eff = (1.0 + w_hf.astype(np.float32)).astype(np.float32)` for all `Qwen3NextRMSNorm` weights (`input_layernorm`, `post_attention_layernorm`, `model.norm`, `q_norm`, `k_norm`). This matches PyTorch `output * (1.0 + self.weight.float())` bit-for-bit on BF16 weights and lets `llm.asm` reuse `rmsnorm_avx2` directly without a `(1 + w)` branch.

2. **`Qwen3NextRMSNormGated` (`modeling_qwen3_next.py:59-75`)** — **`weight` (NO `+1.0`)**:
   Used ONLY by:
   - `model.layers.{l}.linear_attn.norm` (`[128]`, shared across all `32` value heads)

   Formula for head vector $o_h \in \mathbb{R}^{128}$ and gate vector $z_h \in \mathbb{R}^{128}$:
   $$\text{inv\_rms}(o_h) = \frac{1}{\sqrt{\frac{1}{128}\sum_{j=0}^{127} o_{h,j}^2 + \varepsilon}}, \qquad \text{silu}(z) = \frac{z}{1 + e^{-z}}$$
   $$y_{h,j} = \left(o_{h,j} \cdot \text{inv\_rms}(o_h) \cdot w_j\right) \cdot \text{silu}(z_{h,j})$$
   where $w_j$ is `linear_attn.norm.weight[j]` **verbatim** (`1`-centered `init.ones_`, NOT `1 + w`).

---

### 2.2 Gated DeltaNet Layer (`linear_attention`, 36 layers)

Source: `Qwen3NextGatedDeltaNet` (`modeling_qwen3_next.py:642-855`), `causal_conv1d_update` (`320-336`), `l2norm` (`417-420`), `torch_recurrent_gated_delta_rule` (`566-630`).

Let $x = \text{input\_layernorm}(h) \in \mathbb{R}^{2048}$ for the current token $t$.

#### Step 1 — Linear Projections & Exact Channel Ordering (`fix_query_key_value_ordering`, lines 688-715)

1. **`in_proj_qkvz` (`[12288, 2048]`):**
   - `projection_size_qkvz = 2 * key_dim + 2 * value_dim = 2*2048 + 2*4096 = 12288`.
   - **HF safetensors row ordering** is grouped per key head $k_g \in \{0,\dots,15\}$ (`[16, 768, 2048]`):
     - `[0 : 128]`: $q[k_g]$ (`128`)
     - `[128 : 256]`: $k[k_g]$ (`128`)
     - `[256 : 512]`: $v[2 k_g], v[2 k_g + 1]$ (`2 * 128 = 256`)
     - `[512 : 768]`: $z[2 k_g], z[2 k_g + 1]$ (`2 * 128 = 256`)
   - **`.asmbin` v4 canonical row ordering** (reordered at export time along axis `0`):
     `export_qwen3_next_q4.py` de-interleaves rows into 4 contiguous blocks:
     $$W_{\text{qkvz}}^{\text{v4}} = \begin{bmatrix} W_q\ [2048, 2048] \\ W_k\ [2048, 2048] \\ W_v\ [4096, 2048] \\ W_z\ [4096, 2048] \end{bmatrix} \in \mathbb{R}^{12288 \times 2048}$$
     Computing `proj_qkvz = W_qkvz_v4 @ x` directly produces `[q_raw(2048) | k_raw(2048) | v_raw(4096) | z(4096)]`, so `[q_raw | k_raw | v_raw]` (`8192` floats) is already contiguous for `conv1d`.

2. **`in_proj_ba` (`[64, 2048]`):**
   - `projection_size_ba = 2 * num_v_heads = 64`.
   - **HF safetensors row ordering** is grouped per key head $k_g \in \{0,\dots,15\}$ (`[16, 4, 2048]`):
     - `[0 : 2]`: $b[2 k_g], b[2 k_g + 1]$
     - `[2 : 4]`: $a[2 k_g], a[2 k_g + 1]$
   - **`.asmbin` v4 canonical row ordering** (reordered at export time along axis `0`):
     $$W_{\text{ba}}^{\text{v4}} = \begin{bmatrix} W_b\ [32, 2048] \\ W_a\ [32, 2048] \end{bmatrix} \in \mathbb{R}^{64 \times 2048}$$
     Stored in **FP32** (`HDR_IN_PROJ_BA_QUANT = 0`) to preserve full precision on exponential decay `g` and learning rate `beta`.

#### Step 2 — Causal Depthwise `conv1d` + `SiLU` (lines 320-412, 741-765)

- Input vector: $u_t = \text{concat}(q_{\text{raw}}, k_{\text{raw}}, v_{\text{raw}}) \in \mathbb{R}^{8192}$ (`conv_dim = 8192`).
- Weight in HF: `conv1d.weight` of shape `[8192, 1, 4]` (`bias = None`, `groups = 8192`, `kernel_size = 4`).
- **`.asmbin` v4 storage:** transposed to **`float32[4, 8192]`** (`w_conv[k, c] = w_hf[c, 0, k]`) for contiguous SIMD vectorization across channels `c = 0..8191`.
- Per-layer runtime state: `conv_state` of shape `[3, 8192]` (`float32`, zero-initialized at sequence start / `/clear`).
- Exact causal update at step $t$ (sliding window of length $4$ `[s_0, s_1, s_2, u_t]`):
  $$y_c = \sum_{k=0}^{2} s_{k, c} \cdot w_{\text{conv}}[k, c] + u_{t, c} \cdot w_{\text{conv}}[3, c], \qquad y_c \leftarrow \text{silu}(y_c) = \frac{y_c}{1 + e^{-y_c}}$$
  State update in-place: $(s_0, s_1, s_2) \leftarrow (s_1, s_2, u_t)$.
  *(Note: For prefill of $T$ tokens starting from zero state, running this 1-token step for $t = 0 \dots T-1$ is mathematically identical to `causal_conv1d_fn` with `padding=3` and slice `[:, :, :T]`.)*
- Post-conv1d split:
  - $q = y[0 : 2048] \rightarrow [16, 128]$
  - $k = y[2048 : 4096] \rightarrow [16, 128]$
  - $v = y[4096 : 8192] \rightarrow [32, 128]$

#### Step 3 — Decay `g` and Update Gate `beta` (lines 767-769)

For each value head $h \in \{0,\dots,31\}$:
$$\beta_h = \sigma(b_h) = \frac{1}{1 + e^{-b_h}}$$
$$g_h = -\exp(A_{\log}[h]) \cdot \text{softplus}(a_h + \text{dt\_bias}[h])$$
where $\text{softplus}(u) = \ln(1 + e^u)$ (computed stably as $u$ for $u > 20.0$, else $\ln(1 + e^u)$). Note $g_h \le 0$ so $\exp(g_h) \in (0, 1]$.

#### Step 4 — `L2` Normalization, Query Scaling, and GVA Head Expansion (lines 417-420, 586-601)

For each key head $k_g \in \{0,\dots,15\}$ (`head_k_dim = 128`):
$$q[k_g] \leftarrow \frac{q[k_g]}{\sqrt{\sum_{i=0}^{127} q[k_g, i]^2 + 10^{-6}}} \cdot \frac{1}{\sqrt{128}}$$
$$k[k_g] \leftarrow \frac{k[k_g]}{\sqrt{\sum_{i=0}^{127} k[k_g, i]^2 + 10^{-6}}}$$
*(Critical: `l2norm` uses **sum** of squares `+ 1e-6`, NOT mean of squares; and $1/\sqrt{128}$ scaling applies ONLY to $q$, AFTER `l2norm`.)*

Head expansion (`repeat_interleave(2, dim=2)`, lines 586-588):
- Value head $h \in \{0,\dots,31\}$ reads key/query head $k_g = \lfloor h / 2 \rfloor$ (i.e., `v_head` `0,1` share `k_head 0`; `2,3` share `1`; ...; `30,31` share `15`).

#### Step 5 — Recurrent State `S` Update & Readout (lines 605-625)

- Per-layer recurrent state: $S \in \mathbb{R}^{32 \times 128 \times 128}$ (`[num_v_heads, head_k_dim, head_v_dim]`, `float32`, zero-initialized at sequence start / `/clear`).
- For each value head $h \in \{0,\dots,31\}$ with $k_g = \lfloor h / 2 \rfloor$, execute in **exact order**:
  1. **Decay:** $\alpha_h = \exp(g_h)$; $\quad S[h] \leftarrow S[h] \cdot \alpha_h$
  2. **Memory readout:** $\text{kv\_mem}[j] = \sum_{i=0}^{127} S[h, i, j] \cdot k[k_g, i] \quad (j \in 0..127)$
  3. **Delta error:** $\delta[j] = (v[h, j] - \text{kv\_mem}[j]) \cdot \beta_h$
  4. **Rank-1 state update:** $S[h, i, j] \leftarrow S[h, i, j] + k[k_g, i] \cdot \delta[j] \quad (i,j \in 0..127)$
  5. **Query output (from updated $S$):** $o[h, j] = \sum_{i=0}^{127} S[h, i, j] \cdot q[k_g, i] \quad (j \in 0..127)$

#### Step 6 — Gated RMSNorm & Output Projection (lines 846-855)

1. Reshape $o \in \mathbb{R}^{32 \times 128}$ and $z \in \mathbb{R}^{32 \times 128}$.
2. Apply `Qwen3NextRMSNormGated(o[h], z[h])` independently to each head $h \in \{0,\dots,31\}$ using shared `linear_attn.norm.weight` (`[128]`, verbatim `w`).
3. Flatten to $o' \in \mathbb{R}^{4096}$ and project:
   $$\text{attn\_out} = W_{\text{out\_proj}} \cdot o' \in \mathbb{R}^{2048}$$
4. Residual add: $h \leftarrow h + \text{attn\_out}$.

---

### 2.3 Gated Full Attention Layer (`full_attention`, 12 layers)

Source: `Qwen3NextAttention` (`modeling_qwen3_next.py:229-305`), `Qwen3NextRotaryEmbedding` (`78-124`), `apply_rotary_pos_emb` (`146-190`), `eager_attention_forward` (`204-226`).

Let $x = \text{input\_layernorm}(h) \in \mathbb{R}^{2048}$ at sequence position `pos`.

1. **`q_proj` (`[8192, 2048]`) + Exact `Q`/`Gate` Ordering (lines 270-273):**
   - `q_proj` has output dim `num_attention_heads * head_dim * 2 = 16 * 256 * 2 = 8192`.
   - **HF safetensors row ordering** is interleaved **per head** (`[16, 2, 256, 2048]`): for head $h \in \{0,\dots,15\}$, rows `[0:256]` are $Q_h$ and rows `[256:512]` are $\text{gate}_h$.
   - **`.asmbin` v4 canonical row ordering** (reordered at export time):
     $$W_{q}^{\text{v4}} = \begin{bmatrix} W_Q\ [4096, 2048] \\ W_{\text{gate}}\ [4096, 2048] \end{bmatrix} \in \mathbb{R}^{8192 \times 2048}$$
     Followed immediately (zero padding) by `k_proj.weight` (`[512, 2048]`) and `v_proj.weight` (`[512, 2048]`) so a single fused `tp_matmul` over `9216` rows writes `[Q(4096) | Gate(4096) | K(512) | V(512)]`.

2. **`q_norm` and `k_norm` (lines 253-256, 275-276):**
   - Applied per head over `head_dim = 256` using `Qwen3NextRMSNorm` (`(1.0 + w) * norm(x)`, pre-added in `.asmbin` v4).
   - `q` has `16` heads of dim `256`; `k` has `2` heads of dim `256`.

3. **Partial Rotary Position Embedding (`partial_rotary_factor = 0.25`, lines 96-123, 146-190):**
   - `rotary_dim = int(256 * 0.25) = 64`, `half_rot = 32`.
   - Inverse frequencies (`float64` / `float32`):
     $$\theta_j = \text{rope\_theta}^{-2j / 64}, \qquad j \in \{0,\dots,31\}, \quad \text{rope\_theta} = 10^7$$
   - For each head vector $u \in \mathbb{R}^{256}$ (`q` or `k`) at position `pos`:
     - Only indices `[0 : 64]` are rotated using half-split `rotate_half` (`u1 = u[0:32]`, `u2 = u[32:64]`):
       $$u'[j] = u[j] \cos(\text{pos}\cdot\theta_j) - u[j+32] \sin(\text{pos}\cdot\theta_j) \qquad (0 \le j < 32)$$
       $$u'[j+32] = u[j+32] \cos(\text{pos}\cdot\theta_j) + u[j] \sin(\text{pos}\cdot\theta_j) \qquad (0 \le j < 32)$$
     - Indices `[64 : 256]` (`q_pass`, `k_pass`) pass through **unchanged**.

4. **GQA Attention (`16` Q heads / `2` KV heads, group size = `8`):**
   - Update KV-cache at `(layer_full_idx, pos)` (in FP16 when `HDR_FLAG_KV_FP16` is set).
   - Scale factor: $\text{scaling} = 1 / \sqrt{256} = 0.0625$.
   - Causal attention over `0 .. pos`:
     $$\text{attn\_out}_h = \sum_{t=0}^{\text{pos}} \text{softmax}_t\!\left(\frac{q_h \cdot k_{\lfloor h/8 \rfloor, t}}{\sqrt{256}}\right) v_{\lfloor h/8 \rfloor, t} \in \mathbb{R}^{256}$$

5. **Sigmoid Output Gate & `o_proj` (lines 300-303):**
   - Flatten `attn_out` to `[4096]` and gate elementwise:
     $$\text{attn\_gated} = \text{attn\_out} \odot \sigma(\text{gate})$$
   - Project: $\text{out} = W_{\text{o\_proj}} \cdot \text{attn\_gated} \in \mathbb{R}^{2048}$ (`o_proj.weight` `[2048, 4096]`).
   - Residual add: $h \leftarrow h + \text{out}$.

---

### 2.4 Sparse MoE + Gated Shared Expert Block (all 48 layers)

Source: `Qwen3NextSparseMoeBlock` (`modeling_qwen3_next.py:935-955`), `Qwen3NextTopKRouter` (`914-932`), `Qwen3NextExperts` (`875-911`), `Qwen3NextMLP` (`858-871`).

Let $x = \text{post\_attention\_layernorm}(h) \in \mathbb{R}^{2048}$.

1. **Gated Shared Expert:**
   - `shared_gate = silu(W_shared_gate @ x)` (`[512]`), `shared_up = W_shared_up @ x` (`[512]`).
   - `shared_out = W_shared_down @ (shared_gate * shared_up)` (`[2048]`).
   - Scalar gate from `shared_expert_gate.weight` (`[1, 2048]`):
     $$g_{\text{shared}} = \sigma\!\left(\sum_{i=0}^{2047} w_{\text{shared\_gate}}[i] \cdot x[i]\right)$$
   - `shared_out = g_shared * shared_out`.

2. **Top-10 Sparse MoE Router (`512` experts):**
   - `router_logits = W_router @ x` (`[512]`, `mlp.gate.weight` in FP32 `[512, 2048]`).
   - `router_probs = softmax(router_logits)` (in FP32).
   - Select top `k = 10` `(indices, weights)` from `router_probs`.
   - `norm_topk_prob == True`: divide the 10 selected weights by their sum (`weights /= weights.sum()`).

3. **Routed Experts Accumulation & Residual:**
   - Note: In `Qwen/Qwen3-Next-80B-A3B-Instruct` safetensors (`transformers 4.57.0.dev0`), experts are stored as individual 2D weights `model.layers.{l}.mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight` (NOT fused 3D `gate_up_proj` as in newer `transformers` `main`).
   - For each selected `(e, w_e)`:
     $$\text{exp\_out}_e = W_{\text{down}}^{(e)} \left(\text{silu}(W_{\text{gate}}^{(e)} x) \odot (W_{\text{up}}^{(e)} x)\right)$$
   - Combine & residual add:
     $$h \leftarrow h + \text{shared\_out} + \sum_{j=0}^{9} w_{j} \cdot \text{exp\_out}_{e_j}$$

---

## 3. Complete HuggingFace Checkpoint Tensor Inventory

Verified from `model.safetensors.index.json` (`75,944` total keys across `41` shards):
- **Ignored auxiliary MTP tensors (`1,553` keys in shard 41):** all keys matching `^mtp\..*` (`_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]` in `modeling_qwen3_next.py:1033`). Not exported to `.asmbin` v4.
- **Active causal LM tensors (`74,391` keys):**
  - **Global (`3`):**
    - `model.embed_tokens.weight` — `BF16 [151936, 2048]`
    - `model.norm.weight` — `BF16 [2048]`
    - `lm_head.weight` — `BF16 [151936, 2048]`
  - **Per DeltaNet layer (`36` layers × `1,550` tensors = `55,800`):**
    - `model.layers.{l}.input_layernorm.weight` — `BF16 [2048]`
    - `model.layers.{l}.post_attention_layernorm.weight` — `BF16 [2048]`
    - `model.layers.{l}.linear_attn.in_proj_qkvz.weight` — `BF16 [12288, 2048]`
    - `model.layers.{l}.linear_attn.in_proj_ba.weight` — `BF16 [64, 2048]`
    - `model.layers.{l}.linear_attn.conv1d.weight` — `BF16 [8192, 1, 4]`
    - `model.layers.{l}.linear_attn.A_log` — `BF16 [32]`
    - `model.layers.{l}.linear_attn.dt_bias` — `BF16 [32]`
    - `model.layers.{l}.linear_attn.norm.weight` — `BF16 [128]`
    - `model.layers.{l}.linear_attn.out_proj.weight` — `BF16 [2048, 4096]`
    - MoE block (`1,541` tensors): `mlp.gate.weight` `[512, 2048]`, `mlp.shared_expert_gate.weight` `[1, 2048]`, `mlp.shared_expert.{gate,up,down}_proj.weight`, and `512 × 3` `mlp.experts.{e}.{gate,up,down}_proj.weight`.
  - **Per Full Attention layer (`12` layers × `1,549` tensors = `18,588`):**
    - `model.layers.{l}.input_layernorm.weight` — `BF16 [2048]`
    - `model.layers.{l}.post_attention_layernorm.weight` — `BF16 [2048]`
    - `model.layers.{l}.self_attn.q_proj.weight` — `BF16 [8192, 2048]`
    - `model.layers.{l}.self_attn.k_proj.weight` — `BF16 [512, 2048]`
    - `model.layers.{l}.self_attn.v_proj.weight` — `BF16 [512, 2048]`
    - `model.layers.{l}.self_attn.o_proj.weight` — `BF16 [2048, 4096]`
    - `model.layers.{l}.self_attn.q_norm.weight` — `BF16 [256]`
    - `model.layers.{l}.self_attn.k_norm.weight` — `BF16 [256]`
    - MoE block (`1,541` tensors): identical to DeltaNet layers.

Total check: `3 + 36 * 1550 + 12 * 1549 = 74,391`.

---

## 4. `.asmbin` v4 Binary Format Specification

### 4.1 Quantization Row Formats (Unchanged from v2/v3)

All quantized matrix weights use per-row split block quantization (block size = `32`, IEEE-754 `FP16` scales):
- **`Q4_0`:** `row_stride(K, "q4_0") = (K >> 1) + (K >> 4)` bytes (`18 B` per `32` elements). First `K // 2` bytes hold packed nibbles `(u_lo | (u_hi << 4))` with `u = clamp(round(x / scale), -8, 7) + 8`, followed by `K // 32` `float16` scales.
- **`Q8_0`:** `row_stride(K, "q8_0") = K + (K >> 4)` bytes (`34 B` per `32` elements). First `K` bytes hold `int8` values in `[-127, 127]`, followed by `K // 32` `float16` scales.
- All inner dimensions `K` in `Qwen3-Next-80B-A3B-Instruct` (`512`, `2048`, `4096`) are multiples of `32` and `<= Q8_MAX_K` (`16384`).

### 4.2 `.asmbin` v4 File Header (`256` bytes, little-endian)

Bytes `0..127` preserve **exact v1–v3 field offsets**; bytes `128..255` add v4 Qwen3-Next metadata.

| Offset | Size | Name (`constants.inc`) | Type | Value for `Qwen3-Next-80B-A3B` | Description |
|---:|---:|---|---|---:|---|
| `0` | `4` | `HDR_MAGIC` | `char[4]` | `"ASML"` (`0x4C4D5341`) | Magic identifier |
| `4` | `4` | `HDR_VERSION` | `uint32` | `4` (`ASMBIN_VERSION_V4`) | Format version |
| `8` | `4` | `HDR_DIM` | `uint32` | `2048` | `hidden_size` |
| `12` | `4` | `HDR_HIDDEN_DIM` | `uint32` | `512` | `moe_intermediate_size` |
| `16` | `4` | `HDR_N_LAYERS` | `uint32` | `48` | `num_hidden_layers` |
| `20` | `4` | `HDR_N_HEADS` | `uint32` | `16` | Full-attn `num_attention_heads` |
| `24` | `4` | `HDR_N_KV_HEADS` | `uint32` | `2` | Full-attn `num_key_value_heads` |
| `28` | `4` | `HDR_HEAD_DIM` | `uint32` | `256` | Full-attn `head_dim` |
| `32` | `4` | `HDR_VOCAB_SIZE` | `uint32` | `151936` | `vocab_size` |
| `36` | `4` | `HDR_MAX_SEQ_LEN` | `uint32` | e.g. `40960` | Exported max sequence length |
| `40` | `4` | `HDR_RMS_EPS` | `float32` | `1e-6` | `rms_norm_eps` |
| `44` | `4` | `HDR_ROPE_THETA` | `float32` | `10000000.0` | `rope_theta` |
| `48` | `4` | `HDR_EOS_1` | `uint32` | `151645` | `<\|im_end\|>` |
| `52` | `4` | `HDR_EOS_2` | `uint32` | `151643` | `<\|endoftext\|>` |
| `56` | `4` | `HDR_HT_MASK` | `uint32` | `524287` | `(1 << 19) - 1` |
| `60` | `4` | `HDR_FLAGS` | `uint32` | `0x1FFE` (default) | Feature bitmask (see §4.3) |
| `64` | `8` | `HDR_OFF_TOKENIZER` | `uint64` | `align64(...)` | Offset to 64B tokenizer section |
| `72` | `8` | `HDR_OFF_EMBED` | `uint64` | `align64(...)` | Offset to `embed_tokens.weight` |
| `80` | `8` | `HDR_OFF_LAYERS` | `uint64` | `= layer_offsets[0]` | Start of layers region |
| `88` | `8` | `HDR_LAYER_STRIDE` | `uint64` | `0` | Unused in v4 (variable layer size) |
| `96` | `8` | `HDR_OFF_FINAL_NORM` | `uint64` | `align64(...)` | Offset to `model.norm.weight` (`f32[dim]`) |
| `104` | `8` | `HDR_FILE_SIZE` | `uint64` | total bytes | Total file size |
| `112` | `8` | `HDR_OFF_LM_HEAD` | `uint64` | `align64(...)` | Offset to `lm_head.weight` (`0` if tied) |
| `120` | `4` | `HDR_N_EXPERTS` | `uint32` | `512` | `num_experts` |
| `124` | `4` | `HDR_TOP_K` | `uint32` | `10` | `num_experts_per_tok` |
| `128` | `4` | `HDR_FULL_ATTN_INTERVAL` | `uint32` | `4` | `full_attention_interval` |
| `132` | `4` | `HDR_ROTARY_DIM` | `uint32` | `64` | `int(head_dim * partial_rotary_factor)` |
| `136` | `4` | `HDR_LIN_N_K_HEADS` | `uint32` | `16` | `linear_num_key_heads` |
| `140` | `4` | `HDR_LIN_N_V_HEADS` | `uint32` | `32` | `linear_num_value_heads` |
| `144` | `4` | `HDR_LIN_K_HEAD_DIM` | `uint32` | `128` | `linear_key_head_dim` |
| `148` | `4` | `HDR_LIN_V_HEAD_DIM` | `uint32` | `128` | `linear_value_head_dim` |
| `152` | `4` | `HDR_LIN_CONV_KERNEL` | `uint32` | `4` | `linear_conv_kernel_dim` |
| `156` | `4` | `HDR_SHARED_HID_DIM` | `uint32` | `512` | `shared_expert_intermediate_size` |
| `160` | `8` | `HDR_OFF_LAYER_OFFSETS` | `uint64` | `256` | Offset to `uint64[n_layers]` table |
| `168` | `8` | `HDR_OFF_LAYER_TYPES` | `uint64` | `align64(256 + 8*n_layers)` | Offset to `uint8[n_layers]` table |
| `176` | `4` | `HDR_IN_PROJ_BA_QUANT` | `uint32` | `0` | `0 = F32`, `1 = Q8_0`, `2 = Q4_0` |
| `180` | `76` | `HDR_RESERVED` | `uint8[76]` | `0` | Zero-filled reserved bytes |

Struct pack format (Python):
```python
HEADER_V4_FMT = "<4sIIIIIIIIIffIIIIQQQQQQQIIIIIIIIIIQQI76s"  # 256 bytes
```

### 4.3 `HDR_FLAGS` Bitmask

| Bit | Value | Constant | Meaning (Default for Qwen3-Next `Q4_0`) |
|---:|---:|---|---|
| `0` | `1` | `HDR_FLAG_TIED_EMB` | Tied `embed_tokens` / `lm_head` (`0`) |
| `1` | `2` | `HDR_FLAG_QK_NORM` | Per-head `q_norm` / `k_norm` on full attn (`1`) |
| `2` | `4` | `HDR_FLAG_FP16_SCALES` | FP16 block scales in Q4_0 / Q8_0 (`1`) |
| `3` | `8` | `HDR_FLAG_Q4_0` | Main weight matrices are Q4_0 (`1`) |
| `4` | `16` | `HDR_FLAG_NORM_TOPK_PROB` | Normalize top-k MoE weights (`1`) |
| `5` | `32` | `HDR_FLAG_MOE` | Sparse MoE active (`1`) |
| `6` | `64` | `HDR_FLAG_LM_HEAD_Q8` | `lm_head.weight` is Q8_0 (`1`) |
| `7` | `128` | `HDR_FLAG_EMB_Q8` | `embed_tokens.weight` is Q8_0 (`1`) |
| `8` | `256` | `HDR_FLAG_KV_FP16` | Full-attn KV-cache stored as FP16 (`1`) |
| `9` | `512` | `HDR_FLAG_HYBRID_DELTANET` | Hybrid DeltaNet + Full Attn layer tables (`1`) |
| `10` | `1024` | `HDR_FLAG_SHARED_EXPERT` | Gated `shared_expert` + `shared_expert_gate` (`1`) |
| `11` | `2048` | `HDR_FLAG_ATTN_GATE` | Full-attn `q_proj` includes `gate` (`1`) |
| `12` | `4096` | `HDR_FLAG_RMSNORM_PREADDED` | `Qwen3NextRMSNorm` weights stored as `1.0 + w` (`1`) |

Default `HDR_FLAGS` with `--quant q4_0 --lm-head-quant q8_0 --emb-quant q8_0 --kv-fp16`:  
`2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 = 0x1FFE` (`8190`).

### 4.4 Global File Layout & Layer Tables

1. `0 .. 256`: **256-byte `.asmbin` v4 Header**
2. `256 .. align64(256 + 8 * n_layers)`: **`layer_offsets[n_layers]`** (`uint64[]`) — absolute file offsets for layers `0 .. n_layers-1` (`HDR_OFF_LAYER_OFFSETS = 256`; for `48` layers: `384` bytes -> aligned end `640`).
3. `640 .. align64(640 + n_layers)`: **`layer_types[n_layers]`** (`uint8[]`) — `0 = LAYER_TYPE_LINEAR_ATTN` (Gated DeltaNet), `1 = LAYER_TYPE_FULL_ATTN` (Gated Full Attention) (`HDR_OFF_LAYER_TYPES = 640`; for `48` layers: `48` bytes -> aligned end `704`).
4. `HDR_OFF_TOKENIZER`: **64-byte Tokenizer Header + BPE Tables** (identical to v3).
5. `HDR_OFF_EMBED`: `model.embed_tokens.weight` (`[151936, 2048]`, `Q8_0` or `Q4_0` -> `330,612,736 B` in `Q8_0`).
6. `HDR_OFF_LM_HEAD`: `lm_head.weight` (`[151936, 2048]`, `Q8_0` or `Q4_0` -> `330,612,736 B` in `Q8_0`).
7. `HDR_OFF_LAYERS`: `n_layers` variable-size 64B-aligned layer blocks at `layer_offsets[l]`.
8. `HDR_OFF_FINAL_NORM`: `model.norm.weight` (`float32[2048]`, pre-added `1.0 + w_hf`, `8192 B`).

---

### 4.5 Per-Layer Binary Layouts (Relative to `lbase = layer_offsets[l]`)

Both layer types share an identical **MoE + Shared Expert** tail layout appended immediately after their attention section (`align64(pos)`). Numbers in parentheses show exact byte offsets for `Qwen/Qwen3-Next-80B-A3B-Instruct` with `quant = "q4_0"` and `ba_quant = "f32"`.

#### A. Gated DeltaNet Layer (`layer_types[l] == 0`)

| Rel. Offset (`pos`) | Field | Shape & Dtype | Size (Bytes) | Notes |
|---:|---|---|---:|---|
| `0` | `input_layernorm` | `f32[dim]` (`[2048]`) | `8,192` | Pre-added `1.0 + w_hf` |
| `8,192` | `post_attention_layernorm` | `f32[dim]` (`[2048]`) | `8,192` | Pre-added `1.0 + w_hf` |
| `16,384` | `linear_attn.norm` | `f32[head_v_dim]` (`[128]`) | `512` | **Verbatim** `w_hf` (`RMSNormGated`) |
| `16,896` | `linear_attn.A_log` | `f32[num_v_heads]` (`[32]`) | `128` | Raw `A_log` |
| `17,024` | `linear_attn.dt_bias` | `f32[num_v_heads]` (`[32]`) | `128` | Raw `dt_bias` |
| `align64(17,152) = 17,152` | `linear_attn.conv1d` | `f32[conv_k, conv_dim]` (`[4, 8192]`) | `131,072` | Transposed from `[8192, 1, 4]` |
| `align64(148,224) = 148,224` | `linear_attn.in_proj_ba` | `f32[2*num_v_heads, dim]` (`[64, 2048]`) | `524,288` | Reordered `[B(32), A(32)]` |
| `align64(672,512) = 672,512` | `linear_attn.in_proj_qkvz` | `quant[12288, 2048]` (`Q4_0`) | `14,155,776` | Reordered `[Q(2048), K(2048), V(4096), Z(4096)]` |
| `align64(14,828,288) = 14,828,288` | `linear_attn.out_proj` | `quant[2048, 4096]` (`Q4_0`) | `4,718,592` | `row_stride(4096, q4_0) = 2304` |
| `align64(19,546,880) = 19,546,880` | `mlp.gate` (router) | `f32[512, 2048]` | `4,194,304` | FP32 router weights |
| `align64(23,741,184) = 23,741,184` | `mlp.shared_expert_gate` | `f32[2048]` | `8,192` | Squeezed from `[1, 2048]` |
| `align64(23,749,376) = 23,749,376` | `mlp.shared_expert.gate_proj` | `quant[512, 2048]` (`Q4_0`) | `589,824` | Zero gap before `up_proj` |
| `24,339,200` | `mlp.shared_expert.up_proj` | `quant[512, 2048]` (`Q4_0`) | `589,824` | Contiguous with `gate_proj` |
| `align64(24,929,024) = 24,929,024` | `mlp.shared_expert.down_proj` | `quant[2048, 512]` (`Q4_0`) | `589,824` | `row_stride(512, q4_0) = 288` |
| `align64(25,518,848) = 25,518,848` | `mlp.experts[0..511]` | `512 * expert_stride` (`1,769,472`) | `905,969,664` | See §4.5.C |
| **Total DeltaNet layer size** | | | **`931,488,512`** | `~888.34 MiB` |

#### B. Gated Full Attention Layer (`layer_types[l] == 1`)

| Rel. Offset (`pos`) | Field | Shape & Dtype | Size (Bytes) | Notes |
|---:|---|---|---:|---|
| `0` | `input_layernorm` | `f32[dim]` (`[2048]`) | `8,192` | Pre-added `1.0 + w_hf` |
| `8,192` | `self_attn.q_norm` | `f32[head_dim]` (`[256]`) | `1,024` | Pre-added `1.0 + w_hf` |
| `9,216` | `self_attn.k_norm` | `f32[head_dim]` (`[256]`) | `1,024` | Pre-added `1.0 + w_hf` |
| `10,240` | `post_attention_layernorm` | `f32[dim]` (`[2048]`) | `8,192` | Pre-added `1.0 + w_hf` |
| `align64(18,432) = 18,432` | `self_attn.q_proj` | `quant[8192, 2048]` (`Q4_0`) | `9,437,184` | Reordered `[Q(4096), Gate(4096)]`, zero gap |
| `9,455,616` | `self_attn.k_proj` | `quant[512, 2048]` (`Q4_0`) | `589,824` | Zero gap (fused `[Q,Gate,K,V]` matmul) |
| `10,045,440` | `self_attn.v_proj` | `quant[512, 2048]` (`Q4_0`) | `589,824` | Contiguous after `k_proj` |
| `align64(10,635,264) = 10,635,264` | `self_attn.o_proj` | `quant[2048, 4096]` (`Q4_0`) | `4,718,592` | `row_stride(4096, q4_0) = 2304` |
| `align64(15,353,856) = 15,353,856` | `mlp.gate` (router) | `f32[512, 2048]` | `4,194,304` | FP32 router weights |
| `align64(19,548,160) = 19,548,160` | `mlp.shared_expert_gate` | `f32[2048]` | `8,192` | Squeezed from `[1, 2048]` |
| `align64(19,556,352) = 19,556,352` | `mlp.shared_expert.gate_proj` | `quant[512, 2048]` (`Q4_0`) | `589,824` | Zero gap before `up_proj` |
| `20,146,176` | `mlp.shared_expert.up_proj` | `quant[512, 2048]` (`Q4_0`) | `589,824` | Contiguous with `gate_proj` |
| `align64(20,736,000) = 20,736,000` | `mlp.shared_expert.down_proj` | `quant[2048, 512]` (`Q4_0`) | `589,824` | `row_stride(512, q4_0) = 288` |
| `align64(21,325,824) = 21,325,824` | `mlp.experts[0..511]` | `512 * expert_stride` (`1,769,472`) | `905,969,664` | See §4.5.C |
| **Total Full-Attn layer size** | | | **`927,295,488`** | `~884.34 MiB` |

#### C. Per-Expert Layout (Identical to v3)

Relative to `ebase = lbase + off_experts + e * expert_stride`:
- `0`: `experts.{e}.gate_proj.weight` (`[512, 2048]`, `589,824 B`)
- `589,824`: `experts.{e}.up_proj.weight` (`[512, 2048]`, `589,824 B`, zero padding after `gate_proj`)
- `expert_down_off = align64(2 * 512 * 1152) = 1,179,648`: `experts.{e}.down_proj.weight` (`[2048, 512]`, `589,824 B`)
- `expert_stride = align64(1,179,648 + 589,824) = 1,769,472` bytes (`1.6875 MiB`).

---

## 5. Total Model Size & Runtime Memory Budget (`10.0.1.63`)

- **Total `.asmbin` v4 file size (`Q4_0` body, `Q8_0` embed/`lm_head`, `F32` routers/norms/conv/`in_proj_ba`):**
  - Embed + `lm_head`: `~661.2 MB`
  - `36` DeltaNet layers: `36 * 931,488,512 = 33,533,586,432 B` (`~31.23 GiB`)
  - `12` Full-Attention layers: `12 * 927,295,488 = 11,127,545,856 B` (`~10.36 GiB`)
  - Tokenizer (~8 MB) + header/tables: `~8 MB`
  - **Total file size: `~45.33 GB` (`~42.22 GiB`)** (fits in `156 GiB` free host RAM on `10.0.1.63` with >`100 GiB` headroom).
- **Runtime Arena State:**
  - **DeltaNet state (constant, independent of `max_seq_len`):**
    - `conv_state`: `36 * 3 * 8192 * 4 B = 3.375 MiB`
    - `recurrent_state S`: `36 * 32 * 128 * 128 * 4 B = 72.00 MiB`
    - Total DeltaNet state = **`75.375 MiB`**.
  - **Full-Attention KV-Cache (`12` layers × `2` KV heads × `256` dim, FP16):**
    - `12 * 2 * (2 * 256) * 2 B = 24 KiB / token`
    - `ctx = 40960` -> `960 MiB`
    - `ctx = 131072` -> `3.00 GiB`
    - `ctx = 262144` (full native `256K` context!) -> `6.00 GiB`
- **Active Bandwidth Per Generated Token:** `~2.35 GB/token` (`< 2.5B` active params, faster per token than `Qwen3-30B-A3B`!).
