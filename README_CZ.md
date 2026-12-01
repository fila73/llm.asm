# AIOS — Bare-Metal `Qwen3-0.6B`, `30B-A3B` Trio & `Qwen3-Next-80B` OS (`llm.asm` AVX1 + F16C port na Proxmox VE)

Tento repozitář obsahuje port projektu [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (`02-baremetal-os` + `shared/`) na instrukční sadu **AVX1 + SSE4.1/SSSE3 + F16C**, rozšířený o **mapování >4 GiB RAM přes `1 GiB` huge pages, načítání z ACPI NFIT NVDIMM, 2-socket NUMA prokládání, formáty `.asmbin` v3 i v4, `Q4_0` kernely, FP16 KV-cache, MoE + Gated DeltaNet dispatch, nativní `/system` prompt a multi-VM kooperaci v `aios-cli`**, aby běžel nativně pod **KVM (`--cpu host`)** na serveru `10.0.1.63` (`sarkastic`, Proxmox VE 8.4.0, `2× Intel Xeon E5-2420 v2 @ 2.20 GHz`, Ivy Bridge-EN), který nepodporuje AVX2 ani FMA.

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
- `.asmbin` v4 & `Qwen3-Next-80B` (`23bedf2`, `docs/qwen3_next_v4_spec.md` `57a728b`): `256`-bajtová hlavička v4, `layer_offsets`, `layer_types`, `HDR_FLAG_RMSNORM_PREADDED=4096`, AVX1+SSSE3+F16C Gated DeltaNet (`36L`), Gated Full Attention (`12L`, `partial_rotary_factor=0.25` `64/256`, `head_dim=256`, FP16 KV-cache pouze na full-attn vrstvách), `512`-expertní MoE (`top_k=10`, `norm_topk_prob=1`) + `shared_expert` (`shared_expert_gate` sigmoid) a `model_reset_state()` napojený na `/clear` (`conv_state` + `recurrent_state` vynulovány).
- Nativní `/system` prompt & `OS_THINK` (`237cab8`, `c4a86aa`): `TOK_SYSTEM = 8948`, cmdline `sys="..."`, REPL `/system`, `/system off`, `/system <text>` (zachován i po `/clear`), přepínač `OS_THINK=1` v `Makefile`.
- Nástroje: Paralelní čistě NumPy streamovací exportéry [llm.asm/scripts/export_moe_q4.py](llm.asm/scripts/export_moe_q4.py) (`--workers 8 --tmp-dir` + 1-shard prefetch) a [llm.asm/scripts/export_qwen3_next_q4.py](llm.asm/scripts/export_qwen3_next_q4.py) (`74 391` aktivních tenzorů / `75 944` celkem přes `41` shardů, `1 553` `mtp.*` ignorováno), plus referenční verifikátory [llm.asm/scripts/verify_moe_ref.py](llm.asm/scripts/verify_moe_ref.py) a `verify_qwen3_next_ref.py`.

## Ověřené výsledky na `10.0.1.63` (`2× Xeon E5-2420 v2`, `188 GiB` RAM)
- **Velikosti binárek (`AVX1=1 FAST_Q8=1`):**
  - `build/asm-llm`: `15 544 B` statický x86-64 ELF (0 závislostí)
  - `build/asm-llm-os.elf`: `25 084 B` statický Multiboot 1 kernel (0 závislostí)
  - `build/asm-llm-os.iso`: `634 MiB` hybridní BIOS+UEFI ISO (`/var/lib/vz/template/iso/asm-llm-os.iso`, `think=0`)
  - Tenké 30B ISO: `/var/lib/vz/template/iso/asm-llm-30b-os.iso` (`20 MiB`, `MODEL_BIN=none`, `ctx=40960 max_tokens=2048 think=1`)
  - Tenké Next-80B ISO: `/var/lib/vz/template/iso/asm-llm-next-80b-os.iso` (`20 MiB`, `MODEL_BIN=none`, `ctx=40960 max_tokens=2048 think=1`)
- **Audit disassembleru (`objdump -d`):** `0` FMA nebo AVX2-only instrukcí (`AVX1=1`).
- **Matematické unit testy (`llm.asm/scripts/test_math.py`):** VŠE PROŠLO (`fast_expf_avx2` `1.384e-07`, `fast_sincosf` `2.940e-08`/`2.928e-08`, `init_rope_freqs` `4.366e-14`, `rmsnorm_avx2` `2.056e-07`, `silu_mul_avx2` `6.774e-08`, `matmul_q8_0` v1 & v2 `4.768e-07`, `dequant_row_q4_0 = 0.000e+00`, `matmul_q4_0 = 0.000e+00`, `dot_f32_f16 = 3.037e-06`, `saxpy_f32_f16 = 0.000e+00`, `matmul_f32_range = 1.907e-06`).
- **Syntetická parita (`verify_moe_ref.py` & `verify_qwen3_next_ref.py`):**
  - `verify_moe_ref.py`: VŠE PROŠLO (`1T vs 8T max_abs_diff = 0.0`, `cos = 0.9999795`, `8/8` greedy).
  - `verify_qwen3_next_ref.py`: `cos = 0.9999821` (`FAST_Q8=1`) / `1.0000000` (`FAST_Q8=0`), `1T vs 12T max_abs_diff = 0.0`, `8/8` greedy, multi-turn + `/clear` reset stavu prošel; `export_qwen3_next_q4.py` syntetická 2-shard parita `cos = 0.9999771`, `8/8` greedy.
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
- **Úložiště modelů na hostu:** Thin LV `pve/aios-models` rozšířeno na `110 GiB` (`109 GiB` ext4, `75 GiB` obsazeno / `29 GiB` volných; starý `qwen3-30b-a3b-q4_0.asmbin`, `/mnt/aios-models/.tmp` a dočasný `CT 251` vyčištěny a odstraněny).
- **Přehled registrovaných VM (`vm_registry.py`):**
  - **VM `250` (`asm-llm-os`, `Qwen/Qwen3-0.6B`):** `0.00 GB` disk, `6` jader, `3072 MiB` RAM (`balloon: 0`), `ctx=2048`, VirtIO-SCSI DMA boot ~13.3 s; živý `/bench` **`11.92 tok/s`** decode (`12.10 tok/s` prefill), dotaz na hlavní město ČR `12.33 tok/s` decode.
  - **VM `252` (`asm-llm-30b-instruct`, `Qwen/Qwen3-30B-A3B-Instruct-2507` `Q4_0`, Trio):** Export `17 540 579 328` B (`16 728.00 MiB`, `4609.36 s`) -> `/mnt/aios-models/qwen3-30b-a3b-instruct-2507-q4_0.asmbin`; `12` jader (`2×6` NUMA), `8192 MiB` RAM + NVDIMM, `ctx=40960`, `Arena: 3846 MiB`, boot `1429.08 ms`, `numa_maps` 50/50 (`N0=2141184 N1=2141184`); `/bench` prefill **`6.46 tok/s`**, decode **`5.46 tok/s`**; stručná česká `/system` odpověď bez `<think>` a výplní; idle CPU **`4.0%`**.
  - **VM `253` (`asm-llm-30b-coder`, `Qwen/Qwen3-Coder-30B-A3B-Instruct` `Q4_0`, Trio):** Export `17 540 579 328` B (`16 728.00 MiB`, `4516.46 s`) -> `/mnt/aios-models/qwen3-coder-30b-a3b-q4_0.asmbin`; `12` jader (`2×6` NUMA), `8192 MiB` RAM + NVDIMM, `ctx=40960`, `Arena: 3846 MiB`, boot `2083.62 ms`, `numa_maps` 50/50 (`N0=2141184 N1=2141184`); `/bench` prefill **`5.77 tok/s`**, decode **`5.46 tok/s`**; živé `read_file` `<tool_call>` + `query_peer_vm` (`6.59 tok/s` prefill, `5.25 tok/s` decode) + `ask_vm("coder", ...)` prošlo; idle CPU **`4.0%`**.
  - **VM `254` (`asm-llm-next-80b`, `Qwen/Qwen3-Next-80B-A3B-Instruct` `Q4_0`, Trio):** Export `45 334 134 784` B (`43 234.00 MiB` = `42.2207 GiB`, `12280.37 s`) -> `/mnt/aios-models/qwen3-next-80b-a3b-q4_0.asmbin`; `12` jader (`2×6` NUMA), `8192 MiB` RAM (`maxmem=64G`) + NVDIMM, `ctx=40960`, `Arena: 1039 MiB`, boot **`615.60 ms`**, `numa_maps` 50/50 (`N0=5533952 N1=5533952`); `/bench` prefill **`4.22 tok/s`**, decode **`4.05 tok/s`**; český `/system` (`prefill 4.71 tok/s`, `decode 4.13 tok/s`) + anglické uvažování (`prefill 4.65 tok/s`, `decode 4.07 tok/s`), multi-turn (`AURORA-74`) + `/clear` (`Paris`), `ask_vm("next", ...)` -> `391`; idle CPU **`3.0%`**.
  - **VM `255` (`asm-llm-235b-superman`, `Qwen/Qwen3-235B-A22B-Instruct-2507`, Superman slot):** Registrováno v `vm_registry.py` a přepínači `/mode superman`. **Vyexportováno, nasazeno a živě ověřeno 2026-12-01** skriptem [scripts/deploy_superman_235b.sh](scripts/deploy_superman_235b.sh) na thin poolu `jedna` (thin LV `vm-superman-235b` `160G`): `.asmbin` v3 `Q4_0`, `123,9 GiB`, `16384 MiB` RAM, NVDIMM `addr=0x480000000`, `ctx=40960`. Naměřeno: decode `~0,6–0,8 tok/s`, prefill `~0,85–1,0 tok/s`; `qm start` trvá `~5,5 min`, přepnutí `/mode` tedy stojí `~5,5 min` v každém směru (Trio `252`/`253`/`254` je při běhu `255` zastaveno). Neověřeno: tool calling / `/trio` na `255`, dlouhé kontexty, sériový výpis bootu. Podrobnosti a známé problémy: [docs/handoff_superman.md](docs/handoff_superman.md).
- **Současný běh všech 3 Trio VM (`252`, `253`, `254`) vedle `105` & `106`:** `88 GiB` dostupné RAM (`27Gi` free + `62Gi` buff/cache).
- **16 KiB sériové řádky (`4c3d90f`, `61c1ecd`):** OS `LINE_BUF_SIZE = 16384` + `MAX_PROMPT_TOKENS = 20480`; jedno tenké ISO (`20 301 824 B`) sdílené jako `asm-llm-30b-os.iso` i `asm-llm-next-80b-os.iso`, ISA audit `0` AVX2 / `0` FMA. Živý canary na VM `252`: jediný prompt `9490 B` (kódové slovo na začátku i na konci) byl zodpovězen `ZEBRA-7741 QUOKKA-3082 117` bez ořezu (prefill `1950 tok` při `5.55 tok/s`, decode `3.98 tok/s`, `359.67 s`). VM `252`/`253`/`254` restartovány na nové ISO: prokládání NUMA 50/50, idle CPU `3.6–3.8 %`. Bufer systémového promptu v OS zůstává `1024 B` (`/system` <= `1023 B`).
- **Živý test `--trio` (`is_prime(n)`, `--vmid 252`):** exit code `0`, `15 min 40 s`, závěrečný `pytest: 1 passed`, artefakty v `scratch/20261130_071904_…/`.
- **Unit testy CLI (`pytest cli/tests`):** **`80 passed`**.

## Jak se připojit k VM (`250`, `252`, `253`, `254`, `255`)
- **Dedikovaný Rich CLI klient (`Obel Mono` + víceřádkový editor + bezblikový streaming + kooperace Trio/Superman):**
  - Spuštění ve Windows Terminálu s profilem **AIOS CLI** (výchozí VM `252` / `Instruct-2507`, kliknutím přes `aios-wt.cmd` nebo z konzole):
    ```powershell
    aios-wt.cmd              # dvojklik / cmd.exe / PowerShell -> VM 252 (chat)
    aios-wt.cmd --chat       # VM 252 (Instruct-2507)
    aios-wt.cmd --coder      # VM 253 (Coder-30B)
    aios-wt.cmd --next       # VM 254 (Qwen3-Next-80B)
    aios-wt.cmd --superman   # VM 255 (Superman 235B slot)
    aios-wt.cmd --250        # VM 250 (Qwen3-0.6B; bere i --252..--255)
    ```
  - Přímé spuštění v aktuálním terminálu (`.\aios-30b.ps1` volá `.\aios.ps1 --vmid 252`, `.\aios.ps1` spouští VM `250`, případně `--vmid 253|254|255`):
    ```powershell
    .\aios-30b.ps1
    .\aios.ps1 --vmid 254 --once "Vysvětli CPU cache jednou větou :rocket:"
    ```
    *(Při prvním spuštění na novém PC `aios.ps1` automaticky vytvoří `cli\.venv` přes Python 3.11+, nainstaluje `aios-cli` a při chybějícím fontu stáhne i `Obel Mono` + nastaví profil `AIOS CLI` ve Windows Terminálu — předem stačí jen Python 3.11+ a SSH klíč bez hesla na `root@10.0.1.63`.)*
  - **System prompt, přepínání VM & multi-VM kooperace:**
    - `--system <text>` / `--no-system` a živě `/system [text|default|off]` (`DEFAULT_SYSTEM_PROMPT` v `vm_registry.py`).
    - Přepnutí aktivní VM a jednorázové dotazy na peer VM: `/vm [list|id|alias]`, `@coder <prompt>`, `@next <prompt>` (`@<alias> <prompt>`).
    - Meziagentní nástroje `ask_vm` / `ask_coder` (`/coop on|off`, `--no-coop`), plus `/delegate` a `/review`.
    - Deterministický pipeline `/trio <úkol>` (nebo `--trio TASK`, exit code `0` jen při úspěšném závěrečném `pytest`): `254` napíše `spec.md` -> `253` napíše `solution.py` + `test_solution.py` -> lokální `pytest` (`0` tokenů, max `2` opravné iterace) -> `254` review `review.md` (`VERDICT: CRITICAL|OK`, max `1` opravný průchod) -> český souhrn s klikacími odkazy; artefakty v `scratch/YYYYMMDD_HHMMSS_<slug>/` (`/scratch`, `/notes`).
    - Sériové vstupní řádky až 16 KiB (`SERIAL_MAX_BYTES = 16383`, relay po `64 B` chuncích s vyprazdňováním echa; toolbar ukazuje `B/16383`).
    - Proxmox přepínač režimu `/mode [status|trio|superman]` a `--mode trio|superman` (používá `ProxmoxController.start_vm`; časové limity per VM na `VmProfile`: start `VM 255` `900 s`, ostatní `300 s`; explicitní `--timeout` vyhrává).
  - **Ovládání, streaming & lokální nástroje:**
    - Editor: šipky v rámci celého promptu, nový řádek přes `Shift+Enter` / `Ctrl+J` / `Alt+Enter`, odeslání `Enter` (`/multiline`), Tab našeptávač pro `/příkazy` a `:emoji:`, vpravo zarovnaná cesta (`CWD`), append-only bezblikový streaming s automatickým Rich Markdown vykreslením (`/render [on|off]`, `--no-auto-render`), idle timeout (`--timeout`, výchozí `120s` idle / `1800s` strop), živé vzorkování (`/temp`, `/topp`, `/seed` i `--temp`, `--topp`, `--seed`), `/copy [code [n|all|*] [soubor]]`, `/save`, `/export`, `/file`, `/raw`, `/retry`, `/status`, `/bench`, `/think`, `/nothink`, `/clear`.
    - Lokální tool calling (`read_file`, `write_file`, `list_dir`, `search_text`, `powershell`) + vícekolové workflow (`--no-tools`, `--auto-approve`, `--cwd`, `--workflow on|fast|off`, `--max-retries 3`, `/tools`, `/workflow`, `/cwd`, `/ps`, `/ps!`, `/read`).
- **Proxmox Web UI:** `https://10.0.1.63:8006` -> VM `250`, `252`, `253`, `254` (nebo `255`) -> **Console** (noVNC 80×25 VGA + PS/2 klávesnice).
- **Sériový terminál přes SSH:**
  ```bash
  ssh root@10.0.1.63 -t "qm terminal 252"   # případně 250 / 253 / 254
  ```
  *(Po připojení případně stiskni Enter pro zobrazení `asm-llm>`; odpojení přes `Ctrl+O`.)*
- **Příkazy bare-metal konzole:** `/bench`, `/system [off|<text>]`, `/think`, `/nothink`, `/temp [float]`, `/topp [float]`, `/seed [u64|random]`, `/clear`, `/help`, `/halt`.

## Studie využití větší RAM a větších modelů
- Podrobná analýza paměťové propustnosti DDR3-800 na `10.0.1.63`, mapování >4 GiB RAM pomocí 1 GiB huge pages, akcelerace přes 2-socket NUMA + `Q4_0` a odhady `tok/s` pro `Qwen3-1.7B/4B/8B/14B` a `Qwen3-30B-A3B` MoE jsou v [docs/memory_and_scaling_study.md](docs/memory_and_scaling_study.md).
