# AIOS — Bare-Metal `Qwen3-0.6B`, `30B-A3B` Trio & `Qwen3-Next-80B` OS (`llm.asm` AVX1 + F16C Port on Proxmox VE)

This workspace hosts the **AVX1 + SSE4.1/SSSE3 + F16C** port of [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (`02-baremetal-os` + `shared/`), extended with **>4 GiB `1 GiB` huge-page mapping, ACPI NFIT NVDIMM loading, 2-socket NUMA interleaving, `.asmbin` v3 and v4, `Q4_0` kernels, FP16 KV-cache, MoE + Gated DeltaNet dispatch, native `/system` prompt, and multi-VM `aios-cli` cooperation** to boot and run natively under **KVM (`--cpu host`)** on **Intel Ivy Bridge-EN (`2x Xeon E5-2420 v2 @ 2.20 GHz`)** on Proxmox VE (`10.0.1.63`, hostname `sarkastic`), where AVX2 and FMA are not available.

## Architecture & Changes (`AVX1=1`)
- Upstream baseline: `48feccbfd57cb669440f31ff64958d95bb8b848e`
- Compile-time toggle in [llm.asm/Makefile](llm.asm/Makefile): `AVX1 ?= 1` (`-DAVX1_ONLY=$(AVX1)`), preserving `AVX1=0` upstream AVX2+FMA behavior.
- [llm.asm/02-baremetal-os/boot.asm](llm.asm/02-baremetal-os/boot.asm): Under `AVX1_ONLY=1`, checks CPUID leaf 1 `ECX` for `SSSE3 | SSE4.1 | XSAVE | AVX | F16C` instead of requiring FMA or leaf 7 AVX2.
- [llm.asm/02-baremetal-os/kernel.asm](llm.asm/02-baremetal-os/kernel.asm): Reports `(AVX1+F16C, <MHz>)` in the boot banner.
- [llm.asm/02-baremetal-os/drivers.asm](llm.asm/02-baremetal-os/drivers.asm): Emits `\r\n` on COM1 (`serial_putc`) so `qm terminal` / Windows Terminal SSH renders newlines cleanly without staircase indentation.
- [llm.asm/shared/math.asm](llm.asm/shared/math.asm): Replaces FMA (`vfmadd*`/`vfnmadd*`) with `vmul* + vadd*/vsub*`, replaces 256-bit AVX2 integer ops (`vpbroadcastd`/`vpaddd`/`vpslld` in `fast_expf_avx2` and `argmax_f32`) with 128-bit `xmm` splits, replaces `vpbroadcastd` in `silu_mul_avx2` with AVX1 memory-source `vbroadcastss`, and replaces register-source `vbroadcastss ymm, xmm` with `vshufps` + `vinsertf128`.
- [llm.asm/shared/matmul.asm](llm.asm/shared/matmul.asm): Ports `dequant_row_q8_0`, `quantize_x_q8_0`, `matmul_q8_0_range` (`FAST_Q8=1` and `FAST_Q8=0`), `dot_f32_avx2`, and `saxpy_f32_avx2` to AVX1 256-bit FP32 + 128-bit SSSE3/SSE4.1 (`vpabsb`/`vpsignb`/`vpmaddubsw`/`vpmaddwd`/`vpmovsxbd`) + native `F16C` (`vcvtph2ps`), keeping linear 128-bit packing without `vpermd`.

## >4 GiB RAM, NVDIMM & MoE `Q4_0` Upgrades (`6bd359b`, `f7072b5`, `73df004`)
- [llm.asm/02-baremetal-os/boot.asm](llm.asm/02-baremetal-os/boot.asm): Maps `4..512 GiB` using `1 GiB` huge pages (`CPUID 0x80000001` EDX bit 26 `PDPE1GB`, `pdpt_table[4..511]`, flags `0x83`) while preserving `2 MiB` pages (`0..4 GiB`, UC `0x9B` on `0xFE000000..0xFFFFFFFF`).
- [llm.asm/02-baremetal-os/runtime.asm](llm.asm/02-baremetal-os/runtime.asm): 64-bit E820/arena initialization accepting memory `>= 0x100000000` (up to `512 GiB`) while preserving the `[0xF0000000, 0x100000000)` PCI/APIC MMIO hole; adds `0x...` hex parsing in `parse_u64`.
- [llm.asm/02-baremetal-os/smp.asm](llm.asm/02-baremetal-os/smp.asm): Generic `acpi_find_table` (512 GiB ceiling), `acpi_find_nvdimm` parsing ACPI `"NFIT"` SPA Range Type 0 with Persistent Memory GUID (`66F0D379-B4F3-4074-AC43-0D3318B78CDB`), `500 ms` AP startup wait timeout, and explicit `tp_job_type` dispatch (`TP_JOB_Q8_0`, `TP_JOB_Q4_0`, `TP_JOB_GQA`, `TP_JOB_F32`).
- [llm.asm/02-baremetal-os/kernel.asm](llm.asm/02-baremetal-os/kernel.asm), [llm.asm/scripts/mkiso.sh](llm.asm/scripts/mkiso.sh), [llm.asm/Makefile](llm.asm/Makefile): Cmdline `model_addr=`/`model_size=`, loading chain `Multiboot -> model_addr -> ACPI NFIT NVDIMM`, dynamic boot banner (`n_layers`, `Q4_0`/`Q8_0`, `MoE`, `ctx`), `MODEL_BIN=none` thin ISO support, and `os-run-nvdimm` target.
- [llm.asm/shared/matmul.asm](llm.asm/shared/matmul.asm), [llm.asm/shared/math.asm](llm.asm/shared/math.asm), [llm.asm/shared/threads.asm](llm.asm/shared/threads.asm): AVX1+SSSE3+F16C `matmul_q4_0_range` (per-row split `Q4_0` + FP16 scales, 4-row register-blocked + `q8_xsum` offset), `dequant_row_q4_0`, FP16 KV-cache `dot_f32_f16_avx2` & `saxpy_f32_f16_avx2`, FP32 `matmul_f32_range`, and `moe_topk_select` (with `norm_topk_prob`).
- `.asmbin` v3 ([llm.asm/shared/constants.inc](llm.asm/shared/constants.inc), [llm.asm/shared/transformer.asm](llm.asm/shared/transformer.asm)): 128-byte v3 header (`HDR_OFF_LM_HEAD`, `HDR_N_EXPERTS`, `HDR_TOP_K`, new `HDR_FLAGS` for `Q4_0`, `NORM_TOPK_PROB`, `MOE`, `LM_HEAD_Q8`, `EMB_Q8`, `KV_FP16`), untied `lm_head`, FP16 KV-cache (`vcvtps2ph`), and MoE router + top-k expert SwiGLU dispatch.
- `.asmbin` v4 & `Qwen3-Next-80B` (`23bedf2`, `docs/qwen3_next_v4_spec.md` `57a728b`): `256`-byte v4 header, `layer_offsets`, `layer_types`, `HDR_FLAG_RMSNORM_PREADDED=4096`, AVX1+SSSE3+F16C Gated DeltaNet (`36L`), Gated Full Attention (`12L`, `partial_rotary_factor=0.25` `64/256`, `head_dim=256`, FP16 KV-cache only on full-attn layers), `512`-expert MoE (`top_k=10`, `norm_topk_prob=1`) + `shared_expert` (`shared_expert_gate` sigmoid), and `model_reset_state()` wired into `/clear` (`conv_state` + `recurrent_state` zeroed).
- Native `/system` prompt & `OS_THINK` (`237cab8`, `c4a86aa`): `TOK_SYSTEM = 8948`, cmdline `sys="..."`, REPL `/system`, `/system off`, `/system <text>` preserved across `/clear`, plus `OS_THINK=1` support in `Makefile`.
- Tooling: Parallel pure-NumPy streaming exporters [llm.asm/scripts/export_moe_q4.py](llm.asm/scripts/export_moe_q4.py) (`--workers 8 --tmp-dir` + 1-shard prefetch) and [llm.asm/scripts/export_qwen3_next_q4.py](llm.asm/scripts/export_qwen3_next_q4.py) (`74,391` active tensors mapped / `75,944` total across `41` shards, `1,553` `mtp.*` ignored), plus reference verifiers [llm.asm/scripts/verify_moe_ref.py](llm.asm/scripts/verify_moe_ref.py) and `verify_qwen3_next_ref.py`.

## Verified Results on `10.0.1.63` (`2x Xeon E5-2420 v2`, `188 GiB` RAM)
- **Binary sizes (`AVX1=1 FAST_Q8=1`):**
  - `build/asm-llm`: `15,544 B` static x86-64 ELF (zero dynamic dependencies)
  - `build/asm-llm-os.elf`: `25,084 B` static Multiboot 1 ELF (zero dynamic dependencies)
  - `build/asm-llm-os.iso`: `634 MiB` hybrid BIOS+UEFI GRUB ISO (`/var/lib/vz/template/iso/asm-llm-os.iso`, `think=0`)
  - Thin 30B ISO: `/var/lib/vz/template/iso/asm-llm-30b-os.iso` (`20 MiB`, `MODEL_BIN=none`, `ctx=40960 max_tokens=2048 think=1`)
  - Thin Next-80B ISO: `/var/lib/vz/template/iso/asm-llm-next-80b-os.iso` (`20 MiB`, `MODEL_BIN=none`, `ctx=40960 max_tokens=2048 think=1`)
- **Disassembly ISA audit (`objdump -d`):** `0` FMA or AVX2-only instructions (`AVX1=1`).
- **Math/SIMD unit tests (`llm.asm/scripts/test_math.py`):** ALL PASSED (`fast_expf_avx2` `1.384e-07`, `fast_sincosf` `2.940e-08`/`2.928e-08`, `init_rope_freqs` `4.366e-14`, `rmsnorm_avx2` `2.056e-07`, `silu_mul_avx2` `6.774e-08`, `matmul_q8_0` v1 & v2 `4.768e-07`, `dequant_row_q4_0 = 0.000e+00`, `matmul_q4_0 = 0.000e+00`, `dot_f32_f16 = 3.037e-06`, `saxpy_f32_f16 = 0.000e+00`, `matmul_f32_range = 1.907e-06`).
- **Synthetic parity (`verify_moe_ref.py` & `verify_qwen3_next_ref.py`):**
  - `verify_moe_ref.py`: ALL PASSED (`1T vs 8T max_abs_diff = 0.0`, `cos = 0.9999795`, `8/8` greedy).
  - `verify_qwen3_next_ref.py`: `cos = 0.9999821` (`FAST_Q8=1`) / `1.0000000` (`FAST_Q8=0`), `1T vs 12T max_abs_diff = 0.0`, `8/8` greedy, multi-turn + `/clear` state reset passed; `export_qwen3_next_q4.py` synthetic 2-shard parity `cos = 0.9999771`, `8/8` greedy.
- **`Qwen/Qwen3-0.6B` parity (`verify_ref.py` vs NumPy Q8_0 reference):** `.asmbin` v2 (`613.66 MiB`, FP16 scales) — `prompt_tok_match: True`, `cosine_similarity: 0.999698521`, `top10_match: True`, `greedy_match: True (32/32)`, `1T` vs `8T` bit-exact.
- **KVM SMP Scaling (`-m 3G`, `Qwen3-0.6B`, 25 prompt / 50 gen tokens, 100% bit-exact across all counts):**

| vCPUs | Boot Ready | Prefill | Decode |
|---:|---:|---:|---:|
| 1 | 185.63 ms | 11.59 tok/s | 8.13 tok/s |
| 4 | 196.79 ms | 12.08 tok/s | 10.62 tok/s |
| **6** | **198.75 ms** | **12.12 tok/s** | **11.42 tok/s** |
| 8 | 202.29 ms | 11.81 tok/s | 9.95 tok/s |
| 12 | 201.95 ms | 11.91 tok/s | 10.27 tok/s |
| 16 | 212.65 ms | 11.94 tok/s | 10.14 tok/s |

- **2-Socket NUMA NVDIMM baseline (`Qwen3-0.6B`):** Boot `194.66 ms`, `12/12` cores, `numa_maps` `N0=81920 N1=81920` (50/50), prefill `22.12 tok/s`, decode `16.26 tok/s`.
- **Host Model Storage:** Thin LV `pve/aios-models` extended to `110 GiB` (`109 GiB` ext4, `75 GiB` used / `29 GiB` free; old `qwen3-30b-a3b-q4_0.asmbin`, `/mnt/aios-models/.tmp`, and temporary `CT 251` cleaned up & purged).
- **Registered VMs (`vm_registry.py`):**
  - **VM `250` (`asm-llm-os`, `Qwen/Qwen3-0.6B`):** `0.00 GB` disk, `6` cores, `3072 MiB` RAM (`balloon: 0`), `ctx=2048`, VirtIO-SCSI DMA boot ~13.3s; live `/bench` **`11.92 tok/s`** decode (`12.10 tok/s` prefill), Czech capital prompt `12.33 tok/s` decode.
  - **VM `252` (`asm-llm-30b-instruct`, `Qwen/Qwen3-30B-A3B-Instruct-2507` `Q4_0`, Trio):** Exported `17,540,579,328` B (`16,728.00 MiB`, `4609.36 s`) -> `/mnt/aios-models/qwen3-30b-a3b-instruct-2507-q4_0.asmbin`; `12` cores (`2×6` NUMA), `8192 MiB` RAM + NVDIMM, `ctx=40960`, `Arena: 3846 MiB`, boot `1429.08 ms`, `numa_maps` 50/50 (`N0=2141184 N1=2141184`); `/bench` prefill **`6.46 tok/s`**, decode **`5.46 tok/s`**; concise Czech `/system` reply without `<think>` or filler; idle CPU **`4.0%`**.
  - **VM `253` (`asm-llm-30b-coder`, `Qwen/Qwen3-Coder-30B-A3B-Instruct` `Q4_0`, Trio):** Exported `17,540,579,328` B (`16,728.00 MiB`, `4516.46 s`) -> `/mnt/aios-models/qwen3-coder-30b-a3b-q4_0.asmbin`; `12` cores (`2×6` NUMA), `8192 MiB` RAM + NVDIMM, `ctx=40960`, `Arena: 3846 MiB`, boot `2083.62 ms`, `numa_maps` 50/50 (`N0=2141184 N1=2141184`); `/bench` prefill **`5.77 tok/s`**, decode **`5.46 tok/s`**; live `read_file` `<tool_call>` + `query_peer_vm` (`6.59 tok/s` prefill, `5.25 tok/s` decode) + `ask_vm("coder", ...)` passed; idle CPU **`4.0%`**.
  - **VM `254` (`asm-llm-next-80b`, `Qwen/Qwen3-Next-80B-A3B-Instruct` `Q4_0`, Trio):** Exported `45,334,134,784` B (`43,234.00 MiB` = `42.2207 GiB`, `12280.37 s`) -> `/mnt/aios-models/qwen3-next-80b-a3b-q4_0.asmbin`; `12` cores (`2×6` NUMA), `8192 MiB` RAM (`maxmem=64G`) + NVDIMM, `ctx=40960`, `Arena: 1039 MiB`, boot **`615.60 ms`**, `numa_maps` 50/50 (`N0=5533952 N1=5533952`); `/bench` prefill **`4.22 tok/s`**, decode **`4.05 tok/s`**; Czech `/system` (`prefill 4.71 tok/s`, `decode 4.13 tok/s`) + English reasoning (`prefill 4.65 tok/s`, `decode 4.07 tok/s`), multi-turn (`AURORA-74`) + `/clear` (`Paris`), `ask_vm("next", ...)` -> `391`; idle CPU **`3.0%`**.
  - **VM `255` (`asm-llm-235b-superman`, `Qwen/Qwen3-235B-A22B-Instruct-2507`, Superman slot):** Registered in `vm_registry.py` and `/mode superman`. **Exported, deployed and live-verified on 2026-12-01** via [scripts/deploy_superman_235b.sh](scripts/deploy_superman_235b.sh) on thin pool `jedna` (thin LV `vm-superman-235b` `160G`): `.asmbin` v3 `Q4_0`, `123.9 GiB`, `16384 MiB` RAM, NVDIMM `addr=0x480000000`, `ctx=40960`. Measured decode `~0.6–0.8 tok/s`, prefill `~0.85–1.0 tok/s`; `qm start` takes `~5.5 min`, so a `/mode` switch costs `~5.5 min` each way (Trio `252`/`253`/`254` are stopped while `255` runs). Not verified: tool calling / `/trio` on `255`, long contexts, serial boot banner. Details and known issues: [docs/handoff_superman.md](docs/handoff_superman.md).
- **All 3 Trio VMs (`252`, `253`, `254`) running simultaneously alongside `105` & `106`:** `88 GiB` available RAM (`27Gi` free + `62Gi` buff/cache).
- **16 KiB serial lines (`4c3d90f`, `61c1ecd`):** OS `LINE_BUF_SIZE = 16384` + `MAX_PROMPT_TOKENS = 20480`; thin ISO (`20,301,824 B`) shared by `asm-llm-30b-os.iso` and `asm-llm-next-80b-os.iso`, ISA audit `0` AVX2 / `0` FMA. Live canary on VM `252`: a single `9490 B` prompt (code word at start and end) was answered `ZEBRA-7741 QUOKKA-3082 117` without truncation (prefill `1950 tok` at `5.55 tok/s`, decode `3.98 tok/s`, `359.67 s`). VMs `252`/`253`/`254` restarted on the new ISO: 50/50 NUMA interleave, idle CPU `3.6–3.8%`. The OS system-prompt buffer is still `1024 B` (`/system` <= `1023 B`).
- **Live `--trio` test (`is_prime(n)`, `--vmid 252`):** exit code `0`, `15 min 40 s` wall clock, final `pytest: 1 passed`, artifacts in `scratch/20261130_071904_…/`.
- **CLI unit tests (`pytest cli/tests`):** **`80 passed`**.

## How to Use VMs (`250`, `252`, `253`, `254`, `255`)
- **Dedicated Rich CLI (`Obel Mono` + Multiline + Flicker-Free Streaming + Trio/Superman Cooperation):**
  - Launch in Windows Terminal with the **Obel Mono** profile (`AIOS CLI` — defaults to VM `252` / `Instruct-2507`, clickable via `aios-wt.cmd` or from a shell):
    ```powershell
    aios-wt.cmd              # double-click / cmd.exe / PowerShell -> VM 252 (chat)
    aios-wt.cmd --chat       # VM 252 (Instruct-2507)
    aios-wt.cmd --coder      # VM 253 (Coder-30B)
    aios-wt.cmd --next       # VM 254 (Qwen3-Next-80B)
    aios-wt.cmd --superman   # VM 255 (Superman 235B slot)
    aios-wt.cmd --250        # VM 250 (Qwen3-0.6B; also accepts --252..--255)
    ```
  - Launch directly in your current terminal (`.\aios-30b.ps1` calls `.\aios.ps1 --vmid 252`, `.\aios.ps1` defaults to VM `250`, or pass `--vmid 253|254|255`):
    ```powershell
    .\aios-30b.ps1
    .\aios.ps1 --vmid 254 --once "Explain CPU caches in 2 sentences :rocket:"
    ```
    *(On first run on a new PC, `aios.ps1` automatically creates `cli\.venv` using Python 3.11+, installs `aios-cli`, and installs the `Obel Mono` font + Windows Terminal `AIOS CLI` profile if missing — only passwordless SSH to `root@10.0.1.63` is needed beforehand.)*
  - **System prompt, VM switching & multi-VM cooperation:**
    - `--system <text>` / `--no-system` and live `/system [text|default|off]` (`DEFAULT_SYSTEM_PROMPT` in `vm_registry.py`).
    - Switch active VM or query a peer VM inline: `/vm [list|id|alias]`, `@coder <prompt>`, `@next <prompt>` (`@<alias> <prompt>`).
    - Peer collaboration tools `ask_vm` / `ask_coder` (`/coop on|off`, `--no-coop`), plus `/delegate` and `/review`.
    - Deterministic pipeline `/trio <task>` (or `--trio TASK`, exit code `0` only if the final `pytest` passed): `254` writes `spec.md` -> `253` writes `solution.py` + `test_solution.py` -> local `pytest` (`0` tokens, max `2` fix iterations) -> `254` review `review.md` (`VERDICT: CRITICAL|OK`, max `1` fix pass) -> Czech summary with clickable links; artifacts in `scratch/YYYYMMDD_HHMMSS_<slug>/` (`/scratch`, `/notes`).
    - Serial input lines up to 16 KiB (`SERIAL_MAX_BYTES = 16383`, relayed in `64 B` paced chunks with echo draining; toolbar shows `B/16383`).
    - Proxmox mode switcher `/mode [status|trio|superman]` and `--mode trio|superman` (uses `ProxmoxController.start_vm`; per-VM timeouts on `VmProfile`: `VM 255` start `900 s`, others `300 s`; explicit `--timeout` wins).
  - **Keybindings, streaming & local tools:**
    - Multiline cursor navigation, `Shift+Enter` / `Ctrl+J` / `Alt+Enter` newline, `Enter` to send (`/multiline`), Tab-complete for `/commands` and `:emoji:`, bottom toolbar with right-aligned CWD, append-only flicker-free streaming with automatic Rich Markdown post-render (`/render [on|off]`, `--no-auto-render`), idle serial timeout (`--timeout`, default `120s` idle / `1800s` cap), runtime sampling (`/temp`, `/topp`, `/seed`, plus `--temp`, `--topp`, `--seed`), `/copy [code [n|all|*] [filename]]`, `/save`, `/export`, `/file`, `/raw`, `/retry`, `/status`, `/bench`, `/think`, `/nothink`, `/clear`.
    - Local tool calling (`read_file`, `write_file`, `list_dir`, `search_text`, `powershell`) + multi-round workflow (`--no-tools`, `--auto-approve`, `--cwd`, `--workflow on|fast|off`, `--max-retries 3`, `/tools`, `/workflow`, `/cwd`, `/ps`, `/ps!`, `/read`).
- **Proxmox Web UI:** Open `https://10.0.1.63:8006` -> VM `250`, `252`, `253`, `254` (or `255`) -> **Console** (noVNC 80x25 VGA + PS/2 keyboard).
- **Raw Serial Terminal via SSH:**
  ```bash
  ssh root@10.0.1.63 -t "qm terminal 252"   # or 250 / 253 / 254
  ```
  *(Press Enter if the `asm-llm>` prompt isn't visible yet; press `Ctrl+O` to detach from `qm terminal`.)*
- **Built-in REPL commands:** `/bench`, `/system [off|<text>]`, `/think`, `/nothink`, `/temp [float]`, `/topp [float]`, `/seed [u64|random]`, `/clear`, `/help`, `/halt`.

## Memory & Larger-Model Scaling Study
- See [docs/memory_and_scaling_study.md](docs/memory_and_scaling_study.md) for the full analysis of DDR3-800 bandwidth on `10.0.1.63`, >4 GiB `1 GiB` huge-page mapping, `Q4_0` + 2-socket NUMA acceleration, NVDIMM/VirtIO-blk loading, and estimated `tok/s` for `Qwen3-1.7B/4B/8B/14B` and `Qwen3-30B-A3B` MoE.
