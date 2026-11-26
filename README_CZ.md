# AIOS — Bare-Metal Qwen3-0.6B OS (`llm.asm` AVX1 + F16C port na Proxmox VE)

Tento repozitář obsahuje port projektu [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (`02-baremetal-os` + `shared/`) na instrukční sadu **AVX1 + SSE4.1/SSSE3 + F16C**, aby běžel nativně pod **KVM (`--cpu host`)** na serveru `10.0.1.63` (`sarkastic`, Proxmox VE 8.4.0, `2× Intel Xeon E5-2420 v2 @ 2.20 GHz`, Ivy Bridge-EN), který nepodporuje AVX2 ani FMA.

## Přehled změn (`AVX1=1`)
- Výchozí upstream commit: `48feccbfd57cb669440f31ff64958d95bb8b848e`
- Přepínač v [llm.asm/Makefile](llm.asm/Makefile): `AVX1 ?= 1` (`-DAVX1_ONLY=$(AVX1)`), při `AVX1=0` zůstává původní AVX2+FMA kód netknutý.
- [llm.asm/02-baremetal-os/boot.asm](llm.asm/02-baremetal-os/boot.asm): V režimu `AVX1_ONLY=1` kontroluje CPUID leaf 1 `ECX` pro `SSSE3 | SSE4.1 | XSAVE | AVX | F16C` místo FMA a leaf 7 AVX2.
- [llm.asm/02-baremetal-os/kernel.asm](llm.asm/02-baremetal-os/kernel.asm): Zobrazuje `(AVX1+F16C, <MHz>)` v boot banneru.
- [llm.asm/02-baremetal-os/drivers.asm](llm.asm/02-baremetal-os/drivers.asm): Na COM1 (`serial_putc`) převádí `\n` na `\r\n`, takže `qm terminal` přes Windows Terminal / PowerShell SSH odřádkovává čistě bez schodů.
- [llm.asm/shared/math.asm](llm.asm/shared/math.asm): Náhrada FMA za `vmul* + vadd*/vsub*`, 128bitový `xmm` split pro integer operace v `fast_expf_avx2` a `argmax_f32`, memory-source `vbroadcastss` v `silu_mul_avx2` a `vshufps + vinsertf128` místo registrového `vbroadcastss`.
- [llm.asm/shared/matmul.asm](llm.asm/shared/matmul.asm): Port `dequant_row_q8_0`, `quantize_x_q8_0`, `matmul_q8_0_range` (`FAST_Q8=1` i `FAST_Q8=0`), `dot_f32_avx2` a `saxpy_f32_avx2` na AVX1 FP32 + 128bit SSSE3/SSE4.1 + nativní `F16C` (`vcvtph2ps`).

## Ověřené výsledky na `10.0.1.63` (`2× Xeon E5-2420 v2`)
- **Velikosti binárek (`AVX1=1 FAST_Q8=1`):**
  - `build/asm-llm`: `15 544 B` statický x86-64 ELF (0 závislostí)
  - `build/asm-llm-os.elf`: `25 084 B` statický Multiboot 1 kernel (0 závislostí)
  - `build/asm-llm-os.iso`: `634 MiB` hybridní BIOS+UEFI ISO (`/var/lib/vz/template/iso/asm-llm-os.iso`)
- **Audit disassembleru (`objdump -d`):** `0` FMA nebo AVX2-only instrukcí.
- **Matematické unit testy (`scripts/test_math.py`):** VŠE PROŠLO (`fast_expf_avx2` `1.384e-07`, `fast_sincosf` `2.940e-08`/`2.928e-08`, `init_rope_freqs` `4.366e-14`, `rmsnorm_avx2` `2.056e-07`, `silu_mul_avx2` `6.774e-08`, `matmul_q8_0` v1 & v2 `4.768e-07`).
- **Model & parita (`verify_ref.py` vs NumPy Q8_0):** `Qwen/Qwen3-0.6B` `.asmbin` v2 (`613.66 MiB`, FP16 škály) — `cosine_similarity: 0.999698521`, `top10_match: True`, `greedy_match: True (32/32)`, `1T` vs `8T` bitově shodné.
- **KVM SMP škálování (`-m 3G`, 25 prompt / 50 gen tokenů, 100% bitově deterministické):**

| vCPU | Boot Ready | Prefill | Decode |
|---:|---:|---:|---:|
| 1 | 185.63 ms | 11.59 tok/s | 8.13 tok/s |
| 4 | 196.79 ms | 12.08 tok/s | 10.62 tok/s |
| **6** | **198.75 ms** | **12.12 tok/s** | **11.42 tok/s** |
| 8 | 202.29 ms | 11.81 tok/s | 9.95 tok/s |
| 12 | 201.95 ms | 11.91 tok/s | 10.27 tok/s |
| 16 | 212.65 ms | 11.94 tok/s | 10.14 tok/s |

- **Proxmox VE VM `250` (`asm-llm-os`):**
  - `0.00 GB` disk, `6` jader (optimální pro 1 NUMA socket), `3072 MiB` RAM (`balloon: 0`), `--cpu host`, `--scsihw virtio-scsi-pci`, `--scsi0 local:iso/asm-llm-os.iso,media=cdrom` (VirtIO-SCSI DMA nabootuje ISO za ~13.3 s oproti >90 s přes emulované IDE PIO).
  - Živý test na VM `250`: `/bench` **11.92 tok/s** decode (`12.10 tok/s` prefill), dotaz na hlavní město ČR: `"The capital of the Czech Republic is Prague."` (**12.33 tok/s** decode).

## Jak se připojit k VM `250`
- **Dedikovaný Rich CLI klient (`Obel Mono` + víceřádkový editor + živý Markdown + Emoji):**
  - Spuštění ve Windows Terminálu s profilem **AIOS CLI** (font **Obel Mono**):
    ```powershell
    .\aios-wt.ps1
    ```
  - Nebo přímo v aktuálním terminálu:
    ```powershell
    .\aios.ps1
    .\aios.ps1 --once "Vysvětli CPU cache jednou větou :rocket:"
    ```
  - Ovládání: šipky `Nahoru`/`Dolů`/`Doleva`/`Doprava` v rámci celého promptu, nový řádek přes `Shift+Enter` / `Ctrl+J` / `Alt+Enter`, odeslání přes `Enter` (`/multiline` přepíná režim), Tab našeptávač pro `/příkazy` a `:emoji:`, dále `/copy`, `/copy code`, `/save`, `/export`, `/file`, `/raw`, `/retry`, `/status`, `/bench`, `/think`, `/nothink`, `/clear`.
  - **Lokální tool calling (`read_file`, `write_file`, `list_dir`, `search_text`, `powershell`) + vícekolové workflow:** Zapnuto výchozím nastavením (`--no-tools` vypne, `--auto-approve` přeskočí potvrzení `[y/N/a]` pro `write_file`/`powershell`, `--cwd <cesta>` nastaví pracovní adresář, `--workflow on|fast|off`, `--max-retries 3`). Automaticky detekuje úkol, napoví vhodný tool, provede deterministickou i LLM kontrolu (sanity check) a při selhání/halucinaci zkusí úkol až 3× znovu (s auto-`/clear` při plném kontextu). Přímé příkazy: `/tools [on|off|auto|ask|list]`, `/workflow [on|fast|off|status]`, `/cwd [cesta]`, `/ps <příkaz>` (`/ps! <příkaz>` pošle výstup i modelu) a `/read <cesta>`.
- **Proxmox Web UI:** `https://10.0.1.63:8006` -> VM `250 (asm-llm-os)` -> **Console** (noVNC 80×25 VGA + PS/2 klávesnice).
- **Sériový terminál přes SSH:**
  ```bash
  ssh root@10.0.1.63 -t "qm terminal 250"
  ```
  *(Po připojení případně stiskni Enter pro zobrazení `asm-llm>`; odpojení přes `Ctrl+O`.)*
- **Příkazy konzole:** `/bench`, `/think`, `/nothink`, `/clear`, `/help`, `/halt`.

## Studie využití větší RAM a větších modelů
- Podrobná analýza paměťové propustnosti DDR3-800 na `10.0.1.63`, mapování >4 GiB RAM pomocí 1 GiB huge pages, akcelerace přes 2-socket NUMA + `Q4_0` a odhady `tok/s` pro `Qwen3-1.7B/4B/8B/14B` a `Qwen3-30B-A3B` MoE jsou v [docs/memory_and_scaling_study.md](docs/memory_and_scaling_study.md).
