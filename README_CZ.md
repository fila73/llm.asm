# AIOS — Bare-Metal `Qwen3-0.6B` & `Qwen3-30B-A3B` MoE OS (`llm.asm` AVX1 + F16C port na Proxmox VE)

Tento repozitář obsahuje port projektu [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (`02-baremetal-os` + `shared/`) na instrukční sadu **AVX1 + SSE4.1/SSSE3 + F16C**, rozšířený o **mapování >4 GiB RAM přes `1 GiB` huge pages, načítání z ACPI NFIT NVDIMM, 2-socket NUMA prokládání, formát `.asmbin` v3, `Q4_0` kernely, FP16 KV-cache a MoE dispatch**, aby běžel nativně pod **KVM (`--cpu host`)** na serveru `10.0.1.63` (`sarkastic`, Proxmox VE 8.4.0, `2× Intel Xeon E5-2420 v2 @ 2.20 GHz`, Ivy Bridge-EN), který nepodporuje AVX2 ani FMA.

## Přehled změn (`AVX1=1`)
- Výchozí upstream commit: `48feccbfd57cb669440f31ff64958d95bb8b848e`
- Přepínač v [llm.asm/Makefile](llm.asm/Makefile): `AVX1 ?= 1` (`-DAVX1_ONLY=$(AVX1)`), při `AVX1=0` zůstává původní AVX2+FMA kód netknutý.
- [llm.asm/02-baremetal-os/boot.asm](llm.asm/02-baremetal-os/boot.asm): V režimu `AVX1_ONLY=1` kontroluje CPUID leaf 1 `ECX` pro `SSSE3 | SSE4.1 | XSAVE | AVX | F16C` místo FMA a leaf 7 AVX2.
- [llm.asm/02-baremetal-os/kernel.asm](llm.asm/02-baremetal-os/kernel.asm): Zobrazuje `(AVX1+F16C, <MHz>)` v boot banneru.
- [llm.asm/02-baremetal-os/drivers.asm](llm.asm/02-baremetal-os/drivers.asm): Na COM1 (`serial_putc`) převádí `\n` na `\r\n`, takže `qm terminal` přes Windows Terminal / PowerShell SSH odřádkovává čistě bez schodů.
- [llm.asm/shared/math.asm](llm.asm/shared/math.asm): Náhrada FMA za `vmul* + vadd*/vsub*`, 128bitový `xmm` split pro integer operace v `fast_expf_avx2` a `argmax_f32`, memory-source `vbroadcastss` v `silu_mul_avx2` a `vshufps + vinsertf128` místo registrového `vbroadcastss`.
- [llm.asm/shared/matmul.asm](llm.asm/shared/matmul.asm): Port `dequant_row_q8_0`, `quantize_x_q8_0`, `matmul_q8_0_range` (`FAST_Q8=1` i `FAST_Q8=0`), `dot_f32_avx2` a `saxpy_f32_avx2` na AVX1 FP32 + 128bit SSSE3/SSE4.1 + nativní `F16C` (`vcvtph2ps`).

## Rozšíření pro >4 GiB RAM, NVDIMM a MoE `Q4_0` (`6bd359b`, `f7072b5`, `73df004`)
- [llm.asm/02-baremetal-os/boot.asm](llm.asm/02-baremetal-os/boot.asm): Identity-mapování rozsahu `4..512 GiB` pomocí `1 GiB` huge pages (`CPUID 0x80000001` EDX bit 26 `PDPE1GB`, `pdpt_table[4..511]`, příznaky `0x83`), při zachování `2 MiB` stránek (`0..4 GiB`, UC `0x9B` na `0xFE000000..0xFFFFFFFF`).
- [llm.asm/02-baremetal-os/runtime.asm](llm.asm/02-baremetal-os/runtime.asm): 64bitová inicializace E820/areny akceptující paměť `>= 0x100000000` (až do `512 GiB`) při zachování PCI/APIC MMIO okna `[0xF0000000, 0x100000000)`; podpora hex `0x...` v `parse_u64`.
- [llm.asm/02-baremetal-os/smp.asm](llm.asm/02-baremetal-os/smp.asm): Generický `acpi_find_table` (strop `512 GiB`), `acpi_find_nvdimm` parsující ACPI `"NFIT"` SPA Range Type 0 s Persistent Memory GUID (`66F0D379-B4F3-4074-AC43-0D3318B78CDB`), `500 ms` timeout čekání na start AP jader a explicitní dispatch `tp_job_type` (`TP_JOB_Q8_0`, `TP_JOB_Q4_0`, `TP_JOB_GQA`, `TP_JOB_F32`).
- [llm.asm/02-baremetal-os/kernel.asm](llm.asm/02-baremetal-os/kernel.asm), [llm.asm/scripts/mkiso.sh](llm.asm/scripts/mkiso.sh), [llm.asm/Makefile](llm.asm/Makefile): Parametry cmdline `model_addr=`/`model_size=`, řetězec načítání `Multiboot -> model_addr -> ACPI NFIT NVDIMM`, dynamický banner (`n_layers`, `Q4_0`/`Q8_0`, `MoE`, `ctx`), podpora tenkého ISO `MODEL_BIN=none` a cíl `os-run-nvdimm`.
- [llm.asm/shared/matmul.asm](llm.asm/shared/matmul.asm), [llm.asm/shared/math.asm](llm.asm/shared/math.asm), [llm.asm/shared/threads.asm](llm.asm/shared/threads.asm): AVX1+SSSE3+F16C `matmul_q4_0_range` (per-row split `Q4_0` + FP16 škály, 4-row register-blocked + `q8_xsum` offset), `dequant_row_q4_0`, FP16 KV-cache `dot_f32_f16_avx2` & `saxpy_f32_f16_avx2`, FP32 `matmul_f32_range` a `moe_topk_select` (včetně `norm_topk_prob`).
- `.asmbin` v3 ([llm.asm/shared/constants.inc](llm.asm/shared/constants.inc), [llm.asm/shared/transformer.asm](llm.asm/shared/transformer.asm)): 128bajtová hlavička v3 (`HDR_OFF_LM_HEAD`, `HDR_N_EXPERTS`, `HDR_TOP_K`, nové příznaky `HDR_FLAGS` pro `Q4_0`, `NORM_TOPK_PROB`, `MOE`, `LM_HEAD_Q8`, `EMB_Q8`, `KV_FP16`), oddělený `lm_head`, FP16 KV-cache (`vcvtps2ph`), MoE router + top-k expert SwiGLU dispatch.
- Nástroje: Čistě NumPy streamovací exportér [llm.asm/scripts/export_moe_q4.py](llm.asm/scripts/export_moe_q4.py) a syntetický referenční verifikátor [llm.asm/scripts/verify_moe_ref.py](llm.asm/scripts/verify_moe_ref.py).

## Ověřené výsledky na `10.0.1.63` (`2× Xeon E5-2420 v2`)
- **Velikosti binárek (`AVX1=1 FAST_Q8=1`):**
  - `build/asm-llm`: `15 544 B` statický x86-64 ELF (0 závislostí)
  - `build/asm-llm-os.elf`: `25 084 B` statický Multiboot 1 kernel (0 závislostí)
  - `build/asm-llm-os.iso`: `634 MiB` hybridní BIOS+UEFI ISO (`/var/lib/vz/template/iso/asm-llm-os.iso`)
  - Tenké 30B ISO: `/var/lib/vz/template/iso/asm-llm-30b-os.iso` (`20 MiB`, `MODEL_BIN=none`, `ctx=40960 think=0`)
- **Audit disassembleru (`objdump -d`):** `0` FMA nebo AVX2-only instrukcí (`AVX1=1`).
- **Matematické unit testy (`scripts/test_math.py`):** VŠE PROŠLO (`fast_expf_avx2` `1.384e-07`, `fast_sincosf` `2.940e-08`/`2.928e-08`, `init_rope_freqs` `4.366e-14`, `rmsnorm_avx2` `2.056e-07`, `silu_mul_avx2` `6.774e-08`, `matmul_q8_0` v1 & v2 `4.768e-07`, `dequant_row_q4_0 = 0.000e+00`, `matmul_q4_0 = 0.000e+00`, `dot_f32_f16 = 3.037e-06`, `saxpy_f32_f16 = 0.000e+00`, `matmul_f32_range = 1.907e-06`).
- **Syntetická MoE parita (`scripts/verify_moe_ref.py`):** VŠE PROŠLO (`1T vs 12T max_abs_diff = 0.0`, `cos = 0.9999795` oproti Quantized Ref, `8/8` greedy shoda, `cos = 0.9987612` oproti Unquantized FP32 Ref).
- **Model `Qwen/Qwen3-0.6B` & parita (`verify_ref.py` vs NumPy Q8_0):** `.asmbin` v2 (`613.66 MiB`, FP16 škály) — `cosine_similarity: 0.999698521`, `top10_match: True`, `greedy_match: True (32/32)`, `1T` vs `8T` bitově shodné.
- **KVM SMP škálování (`-m 3G`, `Qwen3-0.6B`, 25 prompt / 50 gen tokenů, 100% bitově deterministické):**

| vCPU | Boot Ready | Prefill | Decode |
|---:|---:|---:|---:|
| 1 | 185.63 ms | 11.59 tok/s | 8.13 tok/s |
| 4 | 196.79 ms | 12.08 tok/s | 10.62 tok/s |
| **6** | **198.75 ms** | **12.12 tok/s** | **11.42 tok/s** |
| 8 | 202.29 ms | 11.81 tok/s | 9.95 tok/s |
| 12 | 201.95 ms | 11.91 tok/s | 10.27 tok/s |
| 16 | 212.65 ms | 11.94 tok/s | 10.14 tok/s |

- **2-socket NUMA NVDIMM baseline (`Qwen3-0.6B`):** Boot `194.66 ms`, `12/12` jader, `numa_maps` `N0=81920 N1=81920` (50/50), prefill `22.12 tok/s`, decode `16.26 tok/s`.
- **Proxmox VE VM `250` (`asm-llm-os`, `Qwen3-0.6B`):**
  - `0.00 GB` disk, `6` jader (optimální pro 1 NUMA socket), `3072 MiB` RAM (`balloon: 0`), `--cpu host`, `--scsihw virtio-scsi-pci`, `--scsi0 local:iso/asm-llm-os.iso,media=cdrom` (VirtIO-SCSI DMA nabootuje ISO za ~13.3 s oproti >90 s přes emulované IDE PIO).
  - Živý test na VM `250`: `/bench` **11.92 tok/s** decode (`12.10 tok/s` prefill), dotaz na hlavní město ČR: `"The capital of the Czech Republic is Prague."` (**12.33 tok/s** decode).
- **Proxmox VE VM `252` (`asm-llm-30b-moe`, `Qwen/Qwen3-30B-A3B` MoE `Q4_0`, běží souběžně vedle nedotčené VM `250`):**
  - Úložiště na hostu: 24 GiB thin LV `pve/aios-models` připojené v `/mnt/aios-models/qwen3-30b-a3b-q4_0.asmbin` (`17 540 579 328` bajtů = `16 728.00 MiB`, zarovnáno na 2 MiB; vyexportováno ze všech 16 BF16 shardů / 18 867 tenzorů za `4977.43 s`: `Q4_0` attention & 128 expertů, `Q8_0` embedding a oddělený `lm_head`, FP32 routery, FP16 KV-cache, `max_seq=40960`).
  - Topologie VM: 12 fyzických jader (`2 sockety × 6 jader`, `--numa 1`), 8 GiB RAM (`4096M` na Node 0 + `4096M` na Node 1), NVDIMM `nv0` na fyzické adrese `0x400000000` (`memory-backend-file`, `host-nodes=0-1,policy=interleave,share=off,prealloc=on,prealloc-threads=12`), tenké ISO `/var/lib/vz/template/iso/asm-llm-30b-os.iso` (`20 MiB`, `ctx=40960 think=0`).
  - Naměřeno na VM `252`: boot `2073.91 ms` (`ctx=40960`, `Arena: 3846 MiB`; `308.15 ms` při `ctx=8192` / `Arena: 770 MiB`), `12/12` jader, `numa_maps` přesné rozdělení 50/50 (`N0=2141184 N1=2141184`), **prefill `5.19–6.05 tok/s`, decode `4.93–5.28 tok/s`**, koherentní český výstup a čisté jednozáběrové spuštění `<tool_call>` `write_file` přes `aios-cli`.
  - Úsporný `hlt` + APIC Timer (`2 ms`) / Broadcast Wake IPI (`0x40`) režim v idle (`4db95df`, nasazeno do obou ISO `asm-llm-30b-os.iso` i `asm-llm-os.iso`): snižuje idle CPU VM `252` z `~1188 %` (`100 %` na vCPU) na **`3.67 %` celkem (`0.31 %` na vCPU)** před i po inferenci při zachování lock-free spinu během výpočtu (`5.28 tok/s` decode).
- **Unit testy CLI (`pytest cli/tests`):** `51 passed`.

## Jak se připojit k VM `250` a `252`
- **Dedikovaný Rich CLI klient (`Obel Mono` + víceřádkový editor + bezblikový streaming + Emoji):**
  - Spuštění ve Windows Terminálu s profilem **AIOS CLI** (font **Obel Mono** — výchozí VM `252` / `Qwen3-30B-A3B` MoE, kliknutím přes `aios-wt.cmd` nebo z konzole):
    ```powershell
    aios-wt.cmd              # dvojklik / cmd.exe / PowerShell -> VM 252
    .\aios-wt.ps1            # totéž přímo z PowerShellu -> VM 252
    aios-wt.cmd --250        # přepnutí na VM 250 (bere i -250, /250 nebo --vmid 250)
    ```
  - Přímé spuštění VM `252` (`Qwen3-30B-A3B` MoE) v aktuálním terminálu:
    ```powershell
    .\aios-30b.ps1
    ```
    *(Volá `.\aios.ps1 --vmid 252`. Při prvním spuštění na novém PC `aios.ps1` automaticky vytvoří `cli\.venv` přes Python 3.11+, nainstaluje `aios-cli` a při chybějícím fontu stáhne i `Obel Mono` + nastaví profil `AIOS CLI` ve Windows Terminálu — předem stačí jen Python 3.11+ a SSH klíč bez hesla na `root@10.0.1.63`.)*
  - Přímé spuštění VM `250` (`Qwen3-0.6B`) v aktuálním terminálu:
    ```powershell
    .\aios.ps1
    .\aios.ps1 --once "Vysvětli CPU cache jednou větou :rocket:"
    ```
  - Ovládání: šipky `Nahoru`/`Dolů`/`Doleva`/`Doprava` v rámci celého promptu, nový řádek přes `Shift+Enter` / `Ctrl+J` / `Alt+Enter`, odeslání přes `Enter` (`/multiline` přepíná režim), Tab našeptávač pro `/příkazy` a `:emoji:`, spodní lišta s vpravo zarovnanou aktuální cestou (`CWD`), append-only bezblikový streaming (`AppendOnlyStreamRenderer`) s automatickým Rich Markdown vykreslením po odpovědi (`/render [on|off]`, `--no-auto-render`), sériový idle timeout resetovaný při každém příchozím chunku (`--timeout`, výchozí `120s` idle / `1800s` strop), živé řízení vzorkování (`/temp [float]`, `/topp [float]`, `/seed [u64|random]` i `--temp`, `--topp`, `--seed`), dále `/copy [code [n|all|*] [soubor]]` (`n=0` od konce, nebo uložení do souboru), `/save`, `/export`, `/file`, `/raw`, `/retry`, `/status`, `/bench`, `/think`, `/nothink`, `/clear`.
  - **Lokální tool calling (`read_file`, `write_file`, `list_dir`, `search_text`, `powershell`) + vícekolové workflow:** Zapnuto výchozím nastavením (`--no-tools` vypne, `--auto-approve` přeskočí potvrzení `[y/N/a]` pro `write_file`/`powershell`, `--cwd <cesta>` nastaví pracovní adresář, `--workflow on|fast|off`, `--max-retries 3`). Automaticky detekuje úkol, napoví vhodný tool, provede deterministickou i LLM kontrolu (sanity check) a při selhání/halucinaci zkusí úkol až 3× znovu (s auto-`/clear` při plném kontextu). Přímé příkazy: `/tools [on|off|auto|ask|list]`, `/workflow [on|fast|off|status]`, `/cwd [cesta]`, `/ps <příkaz>` (`/ps! <příkaz>` pošle výstup i modelu) a `/read <cesta>`.
- **Proxmox Web UI:** `https://10.0.1.63:8006` -> VM `250 (asm-llm-os)` nebo VM `252 (asm-llm-30b-moe)` -> **Console** (noVNC 80×25 VGA + PS/2 klávesnice).
- **Sériový terminál přes SSH:**
  ```bash
  ssh root@10.0.1.63 -t "qm terminal 250"
  ssh root@10.0.1.63 -t "qm terminal 252"
  ```
  *(Po připojení případně stiskni Enter pro zobrazení `asm-llm>`; odpojení přes `Ctrl+O`.)*
- **Příkazy konzole:** `/bench`, `/think`, `/nothink`, `/temp [float]`, `/topp [float]`, `/seed [u64|random]`, `/clear`, `/help`, `/halt`.

## Studie využití větší RAM a větších modelů
- Podrobná analýza paměťové propustnosti DDR3-800 na `10.0.1.63`, mapování >4 GiB RAM pomocí 1 GiB huge pages, akcelerace přes 2-socket NUMA + `Q4_0` a odhady `tok/s` pro `Qwen3-1.7B/4B/8B/14B` a `Qwen3-30B-A3B` MoE jsou v [docs/memory_and_scaling_study.md](docs/memory_and_scaling_study.md).
