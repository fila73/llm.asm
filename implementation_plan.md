# Implementation Plan — Bare-Metal Qwen3-0.6B OS (`02-baremetal-os`) on `10.0.1.63`

## Target Environment
- Host: `10.0.1.63` (`sarkastic`), Proxmox VE 8.4.0, QEMU 9.2.0 (`/dev/kvm`)
- CPU: `2x Intel Xeon E5-2420 v2 @ 2.20 GHz` (Ivy Bridge-EN, 12 cores / 24 threads, AVX1 + F16C + SSE4.2 + SSSE3; lacks AVX2 and FMA)
- Memory: `188 GiB` total (~156 GiB free)
- Upstream repo: `alesha-pro/llm.asm` (`48feccbfd57cb669440f31ff64958d95bb8b848e`)

## Phases
1. Initialize local workspace & clone `alesha-pro/llm.asm`.
2. Port `llm.asm` (`Makefile`, `02-baremetal-os/boot.asm`, `02-baremetal-os/kernel.asm`, `shared/math.asm`, `shared/matmul.asm`) behind compile-time `AVX1=1` (`-DAVX1_ONLY=1`) to use AVX1 + SSE4.1/SSSE3 + F16C without AVX2 or FMA.
3. Spin up isolated temporary Debian LXC container (`CT 251`) on `10.0.1.63` with build toolchain (`nasm`, `binutils`, `make`, `python3-numpy`, `grub-*`, `mtools`, `xorriso`).
4. Build Phase 1 & Phase 2 (`AVX1=1 FAST_Q8=1`), audit `objdump -d` for zero AVX2/FMA instructions, run `scripts/test_math.py` on real Ivy Bridge hardware, download `Qwen/Qwen3-0.6B`, export `.asmbin` v2 (FP16 scales), verify Phase 1 inference & determinism, and build hybrid BIOS+UEFI ISO (`build/asm-llm-os.iso`).
5. Benchmark bare-metal OS on KVM (`N=1, 4, 6, 8, 12, 16` vCPUs), verify ISO boot in QEMU KVM SeaBIOS, deploy 0 GB disk Proxmox VE VM `250`, and verify interactive serial console (`asm-llm>`, `/bench`, prompt, `/clear`).
6. Destroy temporary `CT 251`, clean `/tmp` artifacts, update documentation (`README.md`, `README_CZ.md`, `jobs_done.md`, `nice_to_have.md`, `implementation_plan.md`), and commit locally.
