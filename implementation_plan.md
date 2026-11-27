# Implementation Plan — Bare-Metal `Qwen3-0.6B` & `Qwen3-30B-A3B` MoE OS (`02-baremetal-os`) on `10.0.1.63`

Status: **Completed**

## Target Environment
- Host: `10.0.1.63` (`sarkastic`), Proxmox VE 8.4.0, QEMU 9.2.0 (`/dev/kvm`)
- CPU: `2x Intel Xeon E5-2420 v2 @ 2.20 GHz` (Ivy Bridge-EN, 12 cores / 24 threads, AVX1 + F16C + SSE4.2 + SSSE3; lacks AVX2 and FMA)
- Memory: `188 GiB` total (~156 GiB free)
- Upstream repo: `alesha-pro/llm.asm` (`48feccbfd57cb669440f31ff64958d95bb8b848e`)

## Executed Phases — Phase A (`Qwen3-0.6B` / VM `250`)
1. [x] **Workspace & Git Init:** Cloned upstream `alesha-pro/llm.asm` into `llm.asm/` and initialized local git tracking.
2. [x] **AVX1 + SSE4.1/SSSE3 + F16C Port (`AVX1=1`):** Updated `Makefile`, `02-baremetal-os/boot.asm`, `02-baremetal-os/kernel.asm`, `shared/math.asm`, and `shared/matmul.asm` behind `-DAVX1_ONLY=$(AVX1)`.
3. [x] **Isolated Build Environment (`CT 251`):** Provisioned temporary Debian 11 LXC container `251` with `nasm`, `binutils`, `make`, `python3-numpy`, `grub-pc-bin`, `grub-efi-amd64-bin`, `grub-common`, `mtools`, `xorriso`.
4. [x] **Build, Audit, Unit Tests, Model Export & ISO:** Built `asm-llm` (15,544 B) and `asm-llm-os.elf` (25,084 B), audited `objdump -d` (0 AVX2/FMA instructions), passed `scripts/test_math.py`, exported `Qwen/Qwen3-0.6B` to `.asmbin` v2 (`613.66 MiB`), verified `verify_ref.py` (`32/32` greedy match, `1T` vs `8T` bit-exact), and built `asm-llm-os.iso` (`634 MiB`).
5. [x] **KVM Benchmark & Proxmox VE VM `250` Deployment:** Benchmarked `1..16` vCPUs (`6` cores optimal at `11.42 tok/s` batch / `11.92 tok/s` `/bench`), switched ISO controller from emulated IDE PIO (>90s) to VirtIO-SCSI DMA (~13.3s), deployed 0 GB disk VM `250` (`6` cores, `3072 MiB` RAM, `--balloon 0`), verified interactive serial console (`/bench`, prompt, `/clear`).
6. [x] **Cleanup & Documentation:** Destroyed temporary `CT 251`, removed `/tmp` artifacts on `10.0.1.63`, added `.gitattributes` for LF normalization, and updated all project markdown docs.

## Executed Phases — Phase B (>4 GiB RAM, NVDIMM, 2-Socket NUMA, MoE `Q4_0` & VM `252`)
1. [x] **>4 GiB OS, E820/Arena & ACPI NFIT NVDIMM (`6bd359b`):**
   - `02-baremetal-os/boot.asm`: `1 GiB` huge pages (`CPUID 0x80000001` EDX bit 26 `PDPE1GB`) identity-mapping `4..512 GiB` (`pdpt_table[4..511]`, flags `0x83`) while preserving `2 MiB` pages (`0..4 GiB`, UC `0x9B` on `0xFE000000..0xFFFFFFFF`).
   - `02-baremetal-os/runtime.asm`: 64-bit E820/arena init accepting memory `>= 0x100000000` (up to `512 GiB`), preserving `[0xF0000000, 0x100000000)` PCI/APIC MMIO hole; hex `0x...` parsing in `parse_u64`.
   - `02-baremetal-os/smp.asm`: Generic `acpi_find_table` (512 GiB ceiling), `acpi_find_nvdimm` parsing ACPI `"NFIT"` SPA Range Type 0 with Persistent Memory GUID (`66F0D379-B4F3-4074-AC43-0D3318B78CDB`), `500 ms` AP startup wait timeout, explicit `tp_job_type` dispatch (`TP_JOB_Q8_0`, `TP_JOB_Q4_0`, `TP_JOB_GQA`, `TP_JOB_F32`).
   - `02-baremetal-os/kernel.asm`, `scripts/mkiso.sh`, `Makefile`: `model_addr=`/`model_size=` cmdline, loading chain `Multiboot -> model_addr -> ACPI NFIT NVDIMM`, dynamic banner (`n_layers`, `Q4_0`/`Q8_0`, `MoE`, `ctx`), `MODEL_BIN=none` thin ISO support, `os-run-nvdimm` target.
2. [x] **AVX1+SSSE3+F16C `Q4_0`, FP16 KV-Cache & MoE Kernels (`f7072b5`):**
   - `shared/matmul.asm`, `shared/math.asm`, `shared/threads.asm`: `matmul_q4_0_range` (per-row split `Q4_0` + FP16 scales, 4-row register-blocked + `q8_xsum` offset), `dequant_row_q4_0`, FP16 KV-cache `dot_f32_f16_avx2` & `saxpy_f32_f16_avx2`, FP32 `matmul_f32_range`, `moe_topk_select` (with `norm_topk_prob`).
3. [x] **`.asmbin` v3, Untied `lm_head`, FP16 KV-Cache, MoE Dispatch & Tooling (`73df004`):**
   - `shared/constants.inc`, `shared/transformer.asm`: 128-byte v3 header (`HDR_OFF_LM_HEAD`, `HDR_N_EXPERTS`, `HDR_TOP_K`, new `HDR_FLAGS` for `Q4_0`, `NORM_TOPK_PROB`, `MOE`, `LM_HEAD_Q8`, `EMB_Q8`, `KV_FP16`), untied `lm_head`, FP16 KV-cache (`vcvtps2ph`), MoE router + top-k expert SwiGLU dispatch.
   - `scripts/export_moe_q4.py` (pure-NumPy streaming exporter) and `scripts/verify_moe_ref.py` (synthetic reference verifier).
4. [x] **Build, ISA Audit, Math/MoE Parity & 2-Socket NUMA Baseline:**
   - `objdump -d` ISA audit: `0` AVX2/FMA instructions (`AVX1=1`).
   - `scripts/test_math.py`: ALL PASSED (`dequant_row_q4_0 = 0.000e+00`, `matmul_q4_0 = 0.000e+00`, `dot_f32_f16 = 3.037e-06`, `saxpy_f32_f16 = 0.000e+00`, `matmul_f32_range = 1.907e-06`).
   - `scripts/verify_moe_ref.py`: ALL PASSED (`1T vs 12T max_abs_diff = 0.0`, `cos = 0.9999795` vs Quantized Ref, `8/8` greedy match, `cos = 0.9987612` vs Unquantized FP32 Ref).
   - 2-socket NUMA baseline on `Qwen3-0.6B` NVDIMM: boot `194.66 ms`, `12/12` cores, `numa_maps` `N0=81920 N1=81920` (50/50), decode `16.26 tok/s`, prefill `22.12 tok/s`.
5. [x] **Host Storage, Model Export, Proxmox VE VM `252` & Launcher:**
   - Provisioned 24 GiB thin LV `pve/aios-models` mounted at `/mnt/aios-models`; exported `Qwen/Qwen3-30B-A3B` across all 16 BF16 shards / 18,867 tensors in `4977.43 s` to `/mnt/aios-models/qwen3-30b-a3b-q4_0.asmbin` (`17,540,579,328` bytes = `16,728.00 MiB`, 2 MiB-aligned; `Q4_0` attn/128 experts, `Q8_0` embed & untied `lm_head`, FP32 routers, FP16 KV-cache, `max_seq=40960`).
   - Built thin BIOS+UEFI ISO `/var/lib/vz/template/iso/asm-llm-30b-os.iso` (`20 MiB`, `ctx=40960 think=0`).
   - Deployed VM `252` (`asm-llm-30b-moe`, alongside untouched running VM `250`): 12 physical cores (`2 sockets × 6 cores`, `--numa 1`), 8 GiB RAM (`4096M` bound to Node 0 + `4096M` bound to Node 1), NVDIMM `nv0` at physical `0x400000000` (`memory-backend-file`, `host-nodes=0-1,policy=interleave,share=off,prealloc=on,prealloc-threads=12`).
   - Added `aios-30b.ps1` launcher (`aios.ps1 --vmid 252`) and scaled `aios-cli` workflow auto-clear threshold to `0.55 * ctx_max`.
6. [x] **Live Verification & Cleanup:**
   - Verified VM `252`: boot `2073.91 ms` (`ctx=40960`, `Arena: 3846 MiB`; `308.15 ms` at `ctx=8192` / `Arena: 770 MiB`), `12/12` cores, `numa_maps` exact 50/50 split (`N0=2141184 N1=2141184`), prefill `5.19–6.05 tok/s`, decode `4.93–5.28 tok/s`, coherent Czech output & clean single-shot `<tool_call>` `write_file` execution via `aios-cli`.
   - Verified `pytest cli/tests`: `41 passed`.
   - Added `hlt` + APIC Timer/Wake IPI idle sleep (`4db95df`), rebuilt & deployed both ISOs (`/var/lib/vz/template/iso/asm-llm-30b-os.iso`, `asm-llm-os.iso`) via temporary `CT 251` (`--purge`), verified VM `252` idle CPU **`3.67%` total (`0.31%` per vCPU)** pre- and post-inference; VM `250` stopped as requested.
