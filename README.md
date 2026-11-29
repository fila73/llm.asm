# AIOS — Bare-Metal `Qwen3-0.6B` & `Qwen3-30B-A3B` MoE OS (`llm.asm` AVX1 + F16C Port on Proxmox VE)

This workspace hosts the **AVX1 + SSE4.1/SSSE3 + F16C** port of [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (`02-baremetal-os` + `shared/`), extended with **>4 GiB `1 GiB` huge-page mapping, ACPI NFIT NVDIMM loading, 2-socket NUMA interleaving, `.asmbin` v3, `Q4_0` kernels, FP16 KV-cache, and MoE dispatch** to boot and run natively under **KVM (`--cpu host`)** on **Intel Ivy Bridge-EN (`2x Xeon E5-2420 v2 @ 2.20 GHz`)** on Proxmox VE (`10.0.1.63`, hostname `sarkastic`), where AVX2 and FMA are not available.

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
- Tooling: Pure-NumPy streaming exporter [llm.asm/scripts/export_moe_q4.py](llm.asm/scripts/export_moe_q4.py) and synthetic reference verifier [llm.asm/scripts/verify_moe_ref.py](llm.asm/scripts/verify_moe_ref.py).

## Verified Results on `10.0.1.63` (`2x Xeon E5-2420 v2`)
- **Binary sizes (`AVX1=1 FAST_Q8=1`):**
  - `build/asm-llm`: `15,544 B` static x86-64 ELF (zero dynamic dependencies)
  - `build/asm-llm-os.elf`: `25,084 B` static Multiboot 1 ELF (zero dynamic dependencies)
  - `build/asm-llm-os.iso`: `634 MiB` hybrid BIOS+UEFI GRUB ISO (`/var/lib/vz/template/iso/asm-llm-os.iso`)
  - Thin 30B ISO: `/var/lib/vz/template/iso/asm-llm-30b-os.iso` (`20 MiB`, `MODEL_BIN=none`, `ctx=40960 think=0`)
- **Disassembly ISA audit (`objdump -d`):** `0` FMA or AVX2-only instructions (`AVX1=1`).
- **Math/SIMD unit tests (`scripts/test_math.py`):** ALL PASSED (`fast_expf_avx2` `1.384e-07`, `fast_sincosf` `2.940e-08`/`2.928e-08`, `init_rope_freqs` `4.366e-14`, `rmsnorm_avx2` `2.056e-07`, `silu_mul_avx2` `6.774e-08`, `matmul_q8_0` v1 & v2 `4.768e-07`, `dequant_row_q4_0 = 0.000e+00`, `matmul_q4_0 = 0.000e+00`, `dot_f32_f16 = 3.037e-06`, `saxpy_f32_f16 = 0.000e+00`, `matmul_f32_range = 1.907e-06`).
- **MoE synthetic reference parity (`scripts/verify_moe_ref.py`):** ALL PASSED (`1T vs 12T max_abs_diff = 0.0`, `cos = 0.9999795` vs Quantized Ref, `8/8` greedy match, `cos = 0.9987612` vs Unquantized FP32 Ref).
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
- **Live Proxmox VE VM `250` (`asm-llm-os`, `Qwen3-0.6B`):**
  - `0.00 GB` disk, `6` cores (1 NUMA socket), `3072 MiB` RAM (`balloon: 0`), `--cpu host`, `--scsihw virtio-scsi-pci`, `--scsi0 local:iso/asm-llm-os.iso,media=cdrom` (VirtIO-SCSI DMA boots ISO in ~13.3s vs >90s on emulated IDE PIO).
  - Live `/bench` inside VM `250`: `12.10 tok/s` prefill, **`11.92 tok/s`** decode (`cores=6`); prompt `"What is the capital of the Czech Republic? Answer in one short sentence."` -> `"The capital of the Czech Republic is Prague."` (`12.33 tok/s` decode).
- **Live Proxmox VE VM `252` (`asm-llm-30b-moe`, `Qwen/Qwen3-30B-A3B` MoE `Q4_0`, running alongside untouched VM `250`):**
  - Host storage: 24 GiB thin LV `pve/aios-models` mounted at `/mnt/aios-models/qwen3-30b-a3b-q4_0.asmbin` (`17,540,579,328` bytes = `16,728.00 MiB`, 2 MiB-aligned; exported across all 16 BF16 shards / 18,867 tensors in `4977.43 s`: `Q4_0` attention & 128 experts, `Q8_0` embed & untied `lm_head`, FP32 routers, FP16 KV-cache, `max_seq=40960`).
  - VM topology: 12 physical cores (`2 sockets × 6 cores`, `--numa 1`), 8 GiB RAM (`4096M` bound to Node 0 + `4096M` bound to Node 1), NVDIMM `nv0` at physical `0x400000000` (`memory-backend-file`, `host-nodes=0-1,policy=interleave,share=off,prealloc=on,prealloc-threads=12`), thin ISO `/var/lib/vz/template/iso/asm-llm-30b-os.iso` (`20 MiB`, `ctx=40960 think=0`).
  - Measured on VM `252`: boot `2073.91 ms` (`ctx=40960`, `Arena: 3846 MiB`; `308.15 ms` at `ctx=8192` / `Arena: 770 MiB`), `12/12` cores, `numa_maps` exact 50/50 split (`N0=2141184 N1=2141184`), **prefill `5.19–6.05 tok/s`, decode `4.93–5.28 tok/s`**, coherent Czech output & clean single-shot `<tool_call>` `write_file` execution via `aios-cli`.
  - Low-power `hlt` + APIC Timer (`2 ms`) / Broadcast Wake IPI (`0x40`) idle sleep (`4db95df`, deployed to both `asm-llm-30b-os.iso` and `asm-llm-os.iso`): drops VM `252` idle CPU from `~1188%` (`100%` per vCPU) to **`3.67%` total (`0.31%` per vCPU)** pre- and post-inference with lock-free spin preserved during generation (`5.28 tok/s` decode).
- **CLI unit tests (`pytest cli/tests`):** `51 passed`.

## How to Use VMs `250` & `252`
- **Dedicated Rich CLI (`Obel Mono` + Multiline + Flicker-Free Streaming + Emoji):**
  - Launch in Windows Terminal with the **Obel Mono** profile (`AIOS CLI` — defaults to VM `252` / `Qwen3-30B-A3B` MoE, clickable via `aios-wt.cmd` or from a shell):
    ```powershell
    aios-wt.cmd              # double-click / cmd.exe / PowerShell -> VM 252
    .\aios-wt.ps1            # same directly from PowerShell -> VM 252
    aios-wt.cmd --250        # switch to VM 250 (also accepts -250, /250, or --vmid 250)
    ```
  - Launch VM `252` (`Qwen3-30B-A3B` MoE) directly in your current terminal:
    ```powershell
    .\aios-30b.ps1
    ```
    *(Calls `.\aios.ps1 --vmid 252`. On first run on a new PC, `aios.ps1` automatically creates `cli\.venv` using Python 3.11+, installs `aios-cli`, and installs the `Obel Mono` font + Windows Terminal `AIOS CLI` profile if missing — only passwordless SSH to `root@10.0.1.63` is needed beforehand.)*
  - Launch VM `250` (`Qwen3-0.6B`) directly in your current terminal:
    ```powershell
    .\aios.ps1
    .\aios.ps1 --once "Explain CPU caches in 2 sentences :rocket:"
    ```
  - Keybindings: `Up`/`Down`/`Left`/`Right` multiline cursor navigation, `Shift+Enter` / `Ctrl+J` / `Alt+Enter` for newline, `Enter` to send (`/multiline` toggles mode), Tab-complete for `/commands` and `:emoji:` shortcodes, bottom toolbar with right-aligned current CWD, append-only flicker-free streaming (`AppendOnlyStreamRenderer`) with automatic Rich Markdown post-render by default (`/render [on|off]`, `--no-auto-render`), idle serial timeout reset on active chunks (`--timeout`, default `120s` idle / `1800s` total cap), runtime sampling controls (`/temp [float]`, `/topp [float]`, `/seed [u64|random]`, plus `--temp`, `--topp`, `--seed` flags), plus `/copy [code [n|all|*] [filename]]` (`n=0` from end, or save to file), `/save`, `/export`, `/file`, `/raw`, `/retry`, `/status`, `/bench`, `/think`, `/nothink`, `/clear`.
  - **Local Tool Calling (`read_file`, `write_file`, `list_dir`, `search_text`, `powershell`) + Multi-Round Workflow:** Enabled by default (`--no-tools` to disable, `--auto-approve` to skip confirmation on `write_file`/`powershell`, `--cwd <dir>` to set workspace, `--workflow on|fast|off`, `--max-retries 3`). Includes task-hint planning, deterministic + LLM sanity verification with up to 3 auto-retries (plus automatic `/clear` on high context), and direct commands `/tools [on|off|auto|ask|list]`, `/workflow [on|fast|off|status]`, `/cwd [path]`, `/ps <cmd>` (`/ps! <cmd>` sends output to the model), and `/read <path>`.
- **Proxmox Web UI:** Open `https://10.0.1.63:8006` -> VM `250 (asm-llm-os)` or VM `252 (asm-llm-30b-moe)` -> **Console** (noVNC 80x25 VGA + PS/2 keyboard).
- **Raw Serial Terminal via SSH:**
  ```bash
  ssh root@10.0.1.63 -t "qm terminal 250"
  ssh root@10.0.1.63 -t "qm terminal 252"
  ```
  *(Press Enter if the `asm-llm>` prompt isn't visible yet; press `Ctrl+O` to detach from `qm terminal`.)*
- **Built-in REPL commands:** `/bench`, `/think`, `/nothink`, `/temp [float]`, `/topp [float]`, `/seed [u64|random]`, `/clear`, `/help`, `/halt`.

## Memory & Larger-Model Scaling Study
- See [docs/memory_and_scaling_study.md](docs/memory_and_scaling_study.md) for the full analysis of DDR3-800 bandwidth on `10.0.1.63`, >4 GiB `1 GiB` huge-page mapping, `Q4_0` + 2-socket NUMA acceleration, NVDIMM/VirtIO-blk loading, and estimated `tok/s` for `Qwen3-1.7B/4B/8B/14B` and `Qwen3-30B-A3B` MoE.
