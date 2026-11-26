# Implementation Plan — Bare-Metal Qwen3-0.6B OS (`02-baremetal-os`) on `10.0.1.63`

Status: **Completed**

## Target Environment
- Host: `10.0.1.63` (`sarkastic`), Proxmox VE 8.4.0, QEMU 9.2.0 (`/dev/kvm`)
- CPU: `2x Intel Xeon E5-2420 v2 @ 2.20 GHz` (Ivy Bridge-EN, 12 cores / 24 threads, AVX1 + F16C + SSE4.2 + SSSE3; lacks AVX2 and FMA)
- Memory: `188 GiB` total (~156 GiB free)
- Upstream repo: `alesha-pro/llm.asm` (`48feccbfd57cb669440f31ff64958d95bb8b848e`)

## Executed Phases
1. **Workspace & Git Init:** Cloned upstream `alesha-pro/llm.asm` into `llm.asm/` and initialized local git tracking.
2. **AVX1 + SSE4.1/SSSE3 + F16C Port (`AVX1=1`):** Updated `Makefile`, `02-baremetal-os/boot.asm`, `02-baremetal-os/kernel.asm`, `shared/math.asm`, and `shared/matmul.asm` behind `-DAVX1_ONLY=$(AVX1)`.
3. **Isolated Build Environment (`CT 251`):** Provisioned temporary Debian 11 LXC container `251` with `nasm`, `binutils`, `make`, `python3-numpy`, `grub-pc-bin`, `grub-efi-amd64-bin`, `grub-common`, `mtools`, `xorriso`.
4. **Build, Audit, Unit Tests, Model Export & ISO:** Built `asm-llm` (15,544 B) and `asm-llm-os.elf` (25,084 B), audited `objdump -d` (0 AVX2/FMA instructions), passed `scripts/test_math.py`, exported `Qwen/Qwen3-0.6B` to `.asmbin` v2 (`613.66 MiB`), verified `verify_ref.py` (`32/32` greedy match, `1T` vs `8T` bit-exact), and built `asm-llm-os.iso` (`634 MiB`).
5. **KVM Benchmark & Proxmox VE VM `250` Deployment:** Benchmarked `1..16` vCPUs (`6` cores optimal at `11.42 tok/s` batch / `11.92 tok/s` `/bench`), switched ISO controller from emulated IDE PIO (>90s) to VirtIO-SCSI DMA (~13.3s), deployed 0 GB disk VM `250` (`6` cores, `3072 MiB` RAM, `--balloon 0`), verified interactive serial console (`/bench`, prompt, `/clear`).
6. **Cleanup & Documentation:** Destroyed temporary `CT 251`, removed `/tmp` artifacts on `10.0.1.63`, added `.gitattributes` for LF normalization, and updated all project markdown docs.
