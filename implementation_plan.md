# Implementation Plan — Bare-Metal `Qwen3-0.6B`, `30B-A3B` Trio & `Qwen3-Next-80B` (`.asmbin` v4) OS (`02-baremetal-os`) on `10.0.1.63`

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

## Executed Phases — Phase C (`Instruct-2507` VM `252`, `Coder-30B` VM `253`, `.asmbin` v4 `Qwen3-Next-80B` VM `254`, `/system`, Trio Cooperation & Superman Switcher)
1. [x] **Native `/system` Prompt & `OS_THINK` Build Support (`llm.asm/`, commits `237cab8`, `c4a86aa`):**
   - Added native system prompt (`TOK_SYSTEM = 8948`), cmdline `sys="..."`, and REPL `/system`, `/system off`, `/system <text>` preserved across `/clear`.
   - Added `OS_THINK=1` support in `Makefile`; built and deployed `asm-llm-30b-os.iso` (`20M`, `ctx=40960 max_tokens=2048 think=1`), `asm-llm-os.iso` (`634M`, `think=0`), and `asm-llm-next-80b-os.iso` (`20M`, `ctx=40960 max_tokens=2048 think=1`).
2. [x] **`.asmbin` v4 & `Qwen3-Next-80B-A3B-Instruct` Gated DeltaNet + 512-Expert MoE (`llm.asm/`, commit `23bedf2`, `docs/qwen3_next_v4_spec.md` `57a728b`):**
   - `.asmbin` v4 (`256`-byte header, `layer_offsets`, `layer_types`, `HDR_FLAG_RMSNORM_PREADDED=4096`).
   - AVX1+SSSE3+F16C Gated DeltaNet (`36L`), Gated Full Attention (`12L`, `partial_rotary_factor=0.25` `64/256`, `head_dim=256`, FP16 KV-cache only on full-attn layers), `512`-expert MoE (`top_k=10`, `norm_topk_prob=1`) + `shared_expert` (`shared_expert_gate` sigmoid), and `model_reset_state()` wired into `/clear` (`conv_state` + `recurrent_state` zeroed).
   - ISA audit `objdump -d`: `0` AVX2/FMA instructions (`AVX1=1`).
   - `test_math.py`: ALL PASSED; `verify_moe_ref.py`: ALL PASSED (`1T vs 8T max_abs_diff = 0.0`, `cos = 0.9999795`, `8/8` greedy).
   - `verify_qwen3_next_ref.py`: `cos = 0.9999821` (`FAST_Q8=1`) / `1.0000000` (`FAST_Q8=0`), `1T vs 12T max_abs_diff = 0.0`, greedy `8/8`, multi-turn + `/clear` state reset passed.
   - Streamed pure-NumPy parallel exporters: `export_moe_q4.py` (`--workers 8 --tmp-dir` + 1-shard prefetch) and `export_qwen3_next_q4.py` (`74,391` active tensors mapped / `75,944` total across `41` shards, `1,553` `mtp.*` ignored, synthetic 2-shard parity `cos = 0.9999771`, `8/8` greedy).
3. [x] **Host Storage & Deployed Trio VMs (`10.0.1.63`, `188 GiB` RAM, `CT 251` cleaned up & purged):**
   - Extended `pve/aios-models` to `110 GiB` (`109 GiB` ext4, `75 GiB` used / `29 GiB` free), removed old `qwen3-30b-a3b-q4_0.asmbin` and `/mnt/aios-models/.tmp`.
   - **VM `252` (`asm-llm-30b-instruct` — `Qwen/Qwen3-30B-A3B-Instruct-2507` `Q4_0`):** Exported `17,540,579,328` B (`16,728.00 MiB`, `4609.36 s`) -> `/mnt/aios-models/qwen3-30b-a3b-instruct-2507-q4_0.asmbin`; `12` cores (`2×6` NUMA), `8192 MiB` RAM + NVDIMM, `ctx=40960`, `Arena: 3846 MiB`, boot `1429.08 ms`, `numa_maps` 50/50 (`N0=2141184 N1=2141184`); `/bench` prefill **`6.46 tok/s`**, decode **`5.46 tok/s`**; Czech `/system` reply concise without `<think>` or filler; idle CPU **`4.0%`**.
   - **VM `253` (`asm-llm-30b-coder` — `Qwen/Qwen3-Coder-30B-A3B-Instruct` `Q4_0`):** Exported `17,540,579,328` B (`16,728.00 MiB`, `4516.46 s`) -> `/mnt/aios-models/qwen3-coder-30b-a3b-q4_0.asmbin`; `12` cores (`2×6` NUMA), `8192 MiB` RAM + NVDIMM, `ctx=40960`, `Arena: 3846 MiB`, boot `2083.62 ms`, `numa_maps` 50/50 (`N0=2141184 N1=2141184`); `/bench` prefill **`5.77 tok/s`**, decode **`5.46 tok/s`**; live `read_file` `<tool_call>` + `query_peer_vm` (`6.59 tok/s` prefill, `5.25 tok/s` decode) + `ask_vm("coder", ...)` passed; idle CPU **`4.0%`**.
   - **VM `254` (`asm-llm-next-80b` — `Qwen/Qwen3-Next-80B-A3B-Instruct` `Q4_0`):** Exported `45,334,134,784` B (`43,234.00 MiB` = `42.2207 GiB`, `12280.37 s`) -> `/mnt/aios-models/qwen3-next-80b-a3b-q4_0.asmbin`; `12` cores (`2×6` NUMA), `8192 MiB` RAM (`maxmem=64G`) + NVDIMM, `ctx=40960`, `Arena: 1039 MiB`, boot **`615.60 ms`**, `numa_maps` 50/50 (`N0=5533952 N1=5533952`); `/bench` prefill **`4.22 tok/s`**, decode **`4.05 tok/s`**; Czech `/system` (`prefill 4.71 tok/s`, `decode 4.13 tok/s`) + English reasoning (`prefill 4.65 tok/s`, `decode 4.07 tok/s`), multi-turn (`AURORA-74`) + `/clear` (`Paris`), `ask_vm("next", ...)` -> `391`; idle CPU **`3.0%`**.
   - All 3 Trio VMs (`252`, `253`, `254`) running simultaneously alongside `105` & `106` with `88 GiB` available RAM (`27Gi` free + `62Gi` buff/cache).
4. [x] **`aios-cli`, Cooperation & Superman `235B` Mode Support (`dbb0600`, `c9c7605`):**
   - `cli/aios_cli/vm_registry.py` (`250`, `252`, `253`, `254`, `255` + `DEFAULT_SYSTEM_PROMPT`), `--system` / `--no-system` / `/system [text|default|off]`, `/vm [list|id|alias]`, `@<alias> <prompt>`, `ask_vm` / `ask_coder` (`/coop on|off`, `--no-coop`), `/delegate`, `/review`.
   - Proxmox mode switcher `/mode [status|trio|superman]`, `--mode trio|superman`, `ProxmoxController.start_vm` (`--timeout 300`), `aios-wt.ps1` shortcuts (`--250`, `--252`/`--chat`, `--253`/`--coder`, `--254`/`--next`, `--255`/`--superman`), and `scripts/deploy_superman_235b.sh` (ready-to-run host deployment for `VM 255` `Qwen/Qwen3-235B-A22B-Instruct-2507` on `jedna` thin pool).
   - Verified `pytest cli/tests`: `59 passed`.

## Executed Phases — Phase D (Trio v2: `/trio`, 16 KiB Serial Lines, Superman Script Fix; 2026-11-30)
1. [x] **Wave 1.3 — Deterministic `/trio <task>` Pipeline (`283392f`):** `cli/aios_cli/trio.py` (`TrioPipeline`, `TrioRunResult`, `extract_python_files_from_response`, `review_has_critical_issues`), `/trio` in `app.py`, `--trio TASK` in `__main__.py` (exit `0` only if final `pytest` passed). `254` writes `spec.md` -> `253` writes `solution.py` + `test_solution.py` (bounded scratch tool loop, code-block fallback) -> local `pytest` (`0` tokens, max `2` fix iterations) -> `254` review `review.md` with `VERDICT: CRITICAL|OK` (max `1` fix pass) -> Czech summary with clickable links; artifacts in `scratch/YYYYMMDD_HHMMSS_<slug>/`.
2. [x] **Wave 2.1 — 16 KiB Serial Lines in the OS (`4c3d90f`):** `LINE_BUF_SIZE` `1024 -> 16384` (`os_constants.inc:92`), `MAX_PROMPT_TOKENS` `8192 -> 20480` (`shared/constants.inc:130`), `console_readline` defers `vga_update_cursor` until the RX FIFO is empty (`rl_cursor_dirty`). Built in temporary `CT 251` (`make AVX1=1 FAST_Q8=1`), ISA audit `0` AVX2 / `0` FMA, `test_math.py`, `verify_moe_ref.py`, `verify_qwen3_next_ref.py` passed; one thin ISO (`20,301,824 B`) deployed as `asm-llm-30b-os.iso` and `asm-llm-next-80b-os.iso` (old ISOs in `/mnt/aios-models/iso-backup-pre16k/`); `CT 251` purged. OS system-prompt buffer is still `1024 B` (`/system` <= `1023 B`).
3. [x] **Wave 2.2 — Chunked Paced Relay & Derived Budgets (`61c1ecd`):** `SERIAL_MAX_BYTES = 16383` (`transport.py`), `64 B` chunks with `select` echo draining, `256 B` un-echoed window, `10 s` echo-stall timeout; `PEER_PROMPT_BYTES = SERIAL_MAX_BYTES - 512` (`tools.py`), `TRIO_PROMPT_BYTES = SERIAL_MAX_BYTES - 1024` (`trio.py`); `pytest cli/tests`: **`80 passed`**. VMs `252`, `253`, `254` restarted sequentially on the new ISO (model memory 50/50 across NUMA nodes, idle CPU `3.6–3.8%`).
4. [x] **Live Verification:** 8+ KiB canary on VM `252` (single `9490 B` prompt, code words at start and end) answered `ZEBRA-7741 QUOKKA-3082 117` — no truncation. Live `--trio` (`is_prime(n)`, `--vmid 252`, peers `253`/`254`): exit `0`, `15 min 40 s`, final `pytest: 1 passed`.
5. [x] **Wave 2.3 step 1 — `scripts/deploy_superman_235b.sh` fixed (`fa41640`, `2c4543e`):** `--out`, `.tmp` + `--tmp-dir`, `virtio-scsi-pci` CD-ROM, `--boot order=scsi0`, `--balloon 0`, `--memory 12288`, `CT 251` fallback with `EXIT` trap. Verified only by `bash -n` + unit test; **not executed**, `VM 255` still not provisioned.
6. [ ] **Wave 3 — Batched `GEMM` prefill (optional, NOT started):** Decision input: measured prefill on VM `252` is `5.55 tok/s` (`1950` prompt tokens in `~351 s` of the `359.67 s` canary; decode `3.98 tok/s`), and a full `--trio` run takes `~15 min 40 s` wall clock — prefill of long peer prompts dominates, so Wave 3 is only worth it if such latencies are unacceptable.
