# AIOS — Bare-Metal Qwen3-0.6B OS (`llm.asm` AVX1 + F16C Port on Proxmox VE)

This workspace hosts the **AVX1 + SSE4.1/SSSE3 + F16C** port of [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (`02-baremetal-os` + `shared/`), adapted to boot and run natively under **KVM (`--cpu host`)** on **Intel Ivy Bridge-EN (`2x Xeon E5-2420 v2 @ 2.20 GHz`)** on Proxmox VE (`10.0.1.63`, hostname `sarkastic`), where AVX2 and FMA are not available.

## Architecture & Changes (`AVX1=1`)
- Upstream baseline: `48feccbfd57cb669440f31ff64958d95bb8b848e`
- Compile-time toggle in [llm.asm/Makefile](llm.asm/Makefile): `AVX1 ?= 1` (`-DAVX1_ONLY=$(AVX1)`), preserving `AVX1=0` upstream AVX2+FMA behavior.
- [llm.asm/02-baremetal-os/boot.asm](llm.asm/02-baremetal-os/boot.asm): Under `AVX1_ONLY=1`, checks CPUID leaf 1 `ECX` for `SSSE3 | SSE4.1 | XSAVE | AVX | F16C` instead of requiring FMA or leaf 7 AVX2.
- [llm.asm/02-baremetal-os/kernel.asm](llm.asm/02-baremetal-os/kernel.asm): Reports `(AVX1+F16C, <MHz>)` in the boot banner.
- [llm.asm/02-baremetal-os/drivers.asm](llm.asm/02-baremetal-os/drivers.asm): Emits `\r\n` on COM1 (`serial_putc`) so `qm terminal` / Windows Terminal SSH renders newlines cleanly without staircase indentation.
- [llm.asm/shared/math.asm](llm.asm/shared/math.asm): Replaces FMA (`vfmadd*`/`vfnmadd*`) with `vmul* + vadd*/vsub*`, replaces 256-bit AVX2 integer ops (`vpbroadcastd`/`vpaddd`/`vpslld` in `fast_expf_avx2` and `argmax_f32`) with 128-bit `xmm` splits, replaces `vpbroadcastd` in `silu_mul_avx2` with AVX1 memory-source `vbroadcastss`, and replaces register-source `vbroadcastss ymm, xmm` with `vshufps` + `vinsertf128`.
- [llm.asm/shared/matmul.asm](llm.asm/shared/matmul.asm): Ports `dequant_row_q8_0`, `quantize_x_q8_0`, `matmul_q8_0_range` (`FAST_Q8=1` and `FAST_Q8=0`), `dot_f32_avx2`, and `saxpy_f32_avx2` to AVX1 256-bit FP32 + 128-bit SSSE3/SSE4.1 (`vpabsb`/`vpsignb`/`vpmaddubsw`/`vpmaddwd`/`vpmovsxbd`) + native `F16C` (`vcvtph2ps`), keeping linear 128-bit packing without `vpermd`.

## Verified Results on `10.0.1.63` (`2x Xeon E5-2420 v2`)
- **Binary sizes (`AVX1=1 FAST_Q8=1`):**
  - `build/asm-llm`: `15,544 B` static x86-64 ELF (zero dynamic dependencies)
  - `build/asm-llm-os.elf`: `25,084 B` static Multiboot 1 ELF (zero dynamic dependencies)
  - `build/asm-llm-os.iso`: `634 MiB` hybrid BIOS+UEFI GRUB ISO (`/var/lib/vz/template/iso/asm-llm-os.iso`)
- **Disassembly ISA audit (`objdump -d`):** `0` FMA or AVX2-only instructions across `asm-llm-os.elf64`, `asm-llm`, and `test_math`.
- **Math/SIMD unit tests (`scripts/test_math.py`):** ALL PASSED (`fast_expf_avx2` `1.384e-07`, `fast_sincosf` `2.940e-08`/`2.928e-08`, `init_rope_freqs` `4.366e-14`, `rmsnorm_avx2` `2.056e-07`, `silu_mul_avx2` `6.774e-08`, `matmul_q8_0` v1 & v2 `4.768e-07`).
- **Model & Parity (`verify_ref.py` vs NumPy Q8_0 reference):** `Qwen/Qwen3-0.6B` `.asmbin` v2 (`613.66 MiB`, FP16 scales) — `prompt_tok_match: True`, `cosine_similarity: 0.999698521`, `top10_match: True`, `greedy_match: True (32/32)`, `1T` vs `8T` bit-exact.
- **KVM SMP Scaling (`-m 3G`, 25 prompt / 50 gen tokens, 100% bit-exact across all counts):**

| vCPUs | Boot Ready | Prefill | Decode |
|---:|---:|---:|---:|
| 1 | 185.63 ms | 11.59 tok/s | 8.13 tok/s |
| 4 | 196.79 ms | 12.08 tok/s | 10.62 tok/s |
| **6** | **198.75 ms** | **12.12 tok/s** | **11.42 tok/s** |
| 8 | 202.29 ms | 11.81 tok/s | 9.95 tok/s |
| 12 | 201.95 ms | 11.91 tok/s | 10.27 tok/s |
| 16 | 212.65 ms | 11.94 tok/s | 10.14 tok/s |

- **Live Proxmox VE VM `250` (`asm-llm-os`):**
  - `0.00 GB` disk, `6` cores (1 NUMA socket), `3072 MiB` RAM (`balloon: 0`), `--cpu host`, `--scsihw virtio-scsi-pci`, `--scsi0 local:iso/asm-llm-os.iso,media=cdrom` (VirtIO-SCSI DMA boots ISO in ~13.3s vs >90s on emulated IDE PIO).
  - Live `/bench` inside VM `250`: `12.10 tok/s` prefill, **`11.92 tok/s`** decode (`cores=6`); prompt `"What is the capital of the Czech Republic? Answer in one short sentence."` -> `"The capital of the Czech Republic is Prague."` (`12.33 tok/s` decode).

## How to Use VM `250`
- **Dedicated Rich CLI (`Obel Mono` + Multiline + Live Markdown + Emoji):**
  - Launch in Windows Terminal with the **Obel Mono** profile (`AIOS CLI`):
    ```powershell
    .\aios-wt.ps1
    ```
  - Or run directly in your current terminal:
    ```powershell
    .\aios.ps1
    .\aios.ps1 --once "Explain CPU caches in 2 sentences :rocket:"
    ```
  - Keybindings: `Up`/`Down`/`Left`/`Right` multiline cursor navigation, `Shift+Enter` / `Ctrl+J` / `Alt+Enter` for newline, `Enter` to send (`/multiline` toggles mode), Tab-complete for `/commands` and `:emoji:` shortcodes, plus `/copy`, `/copy code`, `/save`, `/export`, `/file`, `/raw`, `/retry`, `/status`, `/bench`, `/think`, `/nothink`, `/clear`.
  - **Local Tool Calling (`read_file`, `write_file`, `list_dir`, `search_text`, `powershell`) + Multi-Round Workflow:** Enabled by default (`--no-tools` to disable, `--auto-approve` to skip confirmation on `write_file`/`powershell`, `--cwd <dir>` to set workspace, `--workflow on|fast|off`, `--max-retries 3`). Includes task-hint planning, deterministic + LLM sanity verification with up to 3 auto-retries (plus automatic `/clear` on high context), and direct commands `/tools [on|off|auto|ask|list]`, `/workflow [on|fast|off|status]`, `/cwd [path]`, `/ps <cmd>` (`/ps! <cmd>` sends output to the model), and `/read <path>`.
- **Proxmox Web UI:** Open `https://10.0.1.63:8006` -> VM `250 (asm-llm-os)` -> **Console** (noVNC 80x25 VGA + PS/2 keyboard).
- **Raw Serial Terminal via SSH:**
  ```bash
  ssh root@10.0.1.63 -t "qm terminal 250"
  ```
  *(Press Enter if the `asm-llm>` prompt isn't visible yet; press `Ctrl+O` to detach from `qm terminal`.)*
- **Built-in REPL commands:** `/bench`, `/think`, `/nothink`, `/clear`, `/help`, `/halt`.

## Memory & Larger-Model Scaling Study
- See [docs/memory_and_scaling_study.md](docs/memory_and_scaling_study.md) for the full analysis of DDR3-800 bandwidth on `10.0.1.63`, >4 GiB `1 GiB` huge-page mapping, `Q4_0` + 2-socket NUMA acceleration, NVDIMM/VirtIO-blk loading, and estimated `tok/s` for `Qwen3-1.7B/4B/8B/14B` and `Qwen3-30B-A3B` MoE.
