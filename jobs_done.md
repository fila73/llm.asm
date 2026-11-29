# Jobs Done

## 2026-11-26 — Bare-Metal `Qwen3-0.6B` (`02-baremetal-os`) nasazeno na Proxmox VE `10.0.1.63`

1. **Audit cílového serveru (`10.0.1.63` / `sarkastic`):**
   - Proxmox VE 8.4.0, QEMU 9.2.0 (`/dev/kvm`), `2× Intel Xeon E5-2420 v2 @ 2.20 GHz` (12C/24T, Ivy Bridge-EN), `188 GiB` RAM (`156 GiB` volných).
   - Zjištěna podpora **AVX1 + F16C + SSE4.2 + SSSE3 + VMX**, ale absence **AVX2** a **FMA**.
2. **Port `llm.asm` na AVX1 + SSE4.1/SSSE3 + F16C (`AVX1=1`):**
   - Upraveny `llm.asm/Makefile`, `llm.asm/02-baremetal-os/boot.asm`, `llm.asm/02-baremetal-os/kernel.asm`, `llm.asm/shared/math.asm`, `llm.asm/shared/matmul.asm`.
   - Zachován původní přepínač `AVX1=0` pro AVX2+FMA systémy.
3. **Izolovaný build a ověření v dočasném `CT 251` (host zůstal čistý):**
   - Přeloženy `build/asm-llm` (`15 544 B`) a `build/asm-llm-os.elf` (`25 084 B`).
   - `objdump -d` audit potvrdil `0` AVX2/FMA instrukcí.
   - `python3 scripts/test_math.py` na reálném CPU Xeon E5-2420 v2 prošel všechny testy (chyba `< 5e-7`, RoPE `< 5e-14`).
   - Stažen `Qwen/Qwen3-0.6B`, vyexportován do `.asmbin` v2 (`613.66 MiB`, FP16 škály).
   - `scripts/verify_ref.py` potvrdil `32/32` greedy shodu s NumPy Q8_0 referencí (`cosine = 0.999698521`) a `1T` vs `8T` bitovou shodu.
   - Vytvořeno hybridní BIOS+UEFI ISO `asm-llm-os.iso` (`634 MiB`) a uloženo do `/var/lib/vz/template/iso/asm-llm-os.iso`.
4. **KVM SMP benchmark & vyřešení pomalého IDE PIO bootu:**
   - Benchmark `1..16` vCPU pod KVM (`-m 3G`) potvrdil bitově shodný výstup na všech jádrech, nejvyšší výkon při **6 jádrech** (`11.42 tok/s` decode, 1 NUMA socket).
   - Diagnostikován pomalý boot z emulovaného IDE CD-ROM (>90 s kvůli 16bit PIO čtení 614 MiB modelu) -> přepnuto na **VirtIO-SCSI CD-ROM (DMA)**, kde ISO bootuje do `asm-llm>` za **13.29 s** (jádro za `~192 ms`).
5. **Nasazení Proxmox VE VM `250` (`asm-llm-os`) & úklid:**
   - Vytvořena a spuštěna bezdisková VM `250` (`0.00 GB` disk, `6` jader, `3072 MiB` RAM, `--balloon 0`, `--cpu host`, `virtio-scsi-pci`, `vga std`, `serial0 socket`).
   - Ověřena živá sériová konzole (`/bench`: `11.92 tok/s` decode; prompt o hlavním městě ČR: `"The capital of the Czech Republic is Prague."`, `12.33 tok/s`; `/clear` -> `ctx=0/2048`).
   - Odstraněn dočasný kontejner `CT 251` i dočasné soubory v `/tmp` na `10.0.1.63`.
6. **Oprava `\r\n` na COM1 & technická studie:**
   - Opraveno `serial_putc` v `02-baremetal-os/drivers.asm` (emituje `\r\n` pro raw terminály jako `qm terminal` ve Windows Terminálu), ISO přebuilděno a znovu nasazeno na VM `250`.
   - Sepsána analýza využití >3 GiB RAM, delšího kontextu a větších modelů (`1.7B`–`30B-A3B MoE`) v `docs/memory_and_scaling_study.md`.
7. **Interaktivní CLI nástroj `aios-cli` + font `Obel Mono`:**
   - Vytvořen balíček `cli/aios_cli` (`prompt_toolkit`, `rich`) + spouštěče `aios.ps1` a `aios-wt.ps1`.
   - Nainstalován font **Obel Mono** (20 TTF řezů do `%LOCALAPPDATA%\Microsoft\Windows\Fonts` + Windows registry + zálohovaný profil `AIOS CLI` ve Windows Terminálu).
   - Implementován víceřádkový editor (U/D/L/R kurzory, `Shift+Enter` / `Ctrl+J` / `Alt+Enter` nový řádek), živý streaming Markdown + `<think>` panel, `:emoji:` shortcodes s Tab našeptávačem, historie, `/copy`, `/copy code`, `/save`, `/export`, `/file`, `/raw`, `/retry`, `/status`, `/bench`, `/clear`.
   - Ověřeno 15 unit testy (`pytest`) i živým dotazem proti VM `250`.
8. **Lokální tool calling + vícekolové workflow v `aios-cli`:**
   - Implementován modul `cli/aios_cli/tools.py` (`read_file`, `write_file`, `list_dir`, `search_text`, `powershell`), tolerantní `<tool_call>` parser pro Qwen3-0.6B, UTF-8 bezpečný truncation a potvrzování mutujících akcí (`[y/N/a(lways)]`).
   - Implementováno vícekolové workflow v `cli/aios_cli/workflow.py` (`detect_task_hints` → spuštění toolu → deterministická + LLM sanity kontrola → automatický retry až 3× s auto-`/clear` při plném kontextu).
   - Propojeno s `app.py` (`/tools`, `/workflow`, `/cwd`, `/ps`, `/ps!`, `/read`) a `__main__.py` (`--no-tools`, `--auto-approve`, `--cwd`, `--workflow`, `--max-retries`).
   - Ověřeno 36 unit testy (`pytest`: `test_cli.py` + `test_tools.py` + `test_workflow.py`) i živě proti VM `250`.

## 2026-11-27 — Bare-Metal `Qwen/Qwen3-30B-A3B` MoE `Q4_0` & 2-Socket NUMA (VM `252`)

9. **OS rozšíření pro >4 GiB RAM, ACPI NFIT NVDIMM & 2-socket NUMA (`llm.asm/`, commit `6bd359b`):**
   - `02-baremetal-os/boot.asm`: Přidáno `1 GiB` huge-page mapování (`CPUID 0x80000001` EDX bit 26 `PDPE1GB`) pro `4..512 GiB` (`pdpt_table[4..511]`, příznaky `0x83`) při zachování `2 MiB` stránek (`0..4 GiB`, UC `0x9B` na `0xFE000000..0xFFFFFFFF`).
   - `02-baremetal-os/runtime.asm`: 64bitová inicializace E820/areny akceptující paměť `>= 0x100000000` (do `512 GiB`) při zachování PCI/APIC MMIO okna `[0xF0000000, 0x100000000)`; podpora hex `0x...` v `parse_u64`.
   - `02-baremetal-os/smp.asm`: Generický `acpi_find_table` (strop `512 GiB`), `acpi_find_nvdimm` parsující ACPI `"NFIT"` SPA Range Type 0 s Persistent Memory GUID (`66F0D379-B4F3-4074-AC43-0D3318B78CDB`), `500 ms` timeout čekání na start AP jader a explicitní `tp_job_type` dispatch (`TP_JOB_Q8_0`, `TP_JOB_Q4_0`, `TP_JOB_GQA`, `TP_JOB_F32`).
   - `02-baremetal-os/kernel.asm`, `scripts/mkiso.sh`, `Makefile`: Podpora `model_addr=`/`model_size=`, řetězec načítání `Multiboot -> model_addr -> ACPI NFIT NVDIMM`, dynamický banner (`n_layers`, `Q4_0`/`Q8_0`, `MoE`, `ctx`), tenké ISO `MODEL_BIN=none` a cíl `os-run-nvdimm`.
10. **AVX1+SSSE3+F16C `Q4_0` kernely, FP16 KV-cache & MoE top-k (`llm.asm/`, commit `f7072b5`):**
    - `shared/matmul.asm`, `shared/math.asm`, `shared/threads.asm`: Implementováno `matmul_q4_0_range` (per-row split `Q4_0` + FP16 škály, 4-row register-blocked + `q8_xsum` offset), `dequant_row_q4_0`, FP16 KV-cache `dot_f32_f16_avx2` & `saxpy_f32_f16_avx2`, FP32 `matmul_f32_range` a `moe_topk_select` (včetně `norm_topk_prob`).
11. **`.asmbin` v3, oddělený `lm_head`, FP16 KV-cache, MoE dispatch & nástroje (`llm.asm/`, commit `73df004`):**
    - `shared/constants.inc`, `shared/transformer.asm`: 128bajtová hlavička v3 (`HDR_OFF_LM_HEAD`, `HDR_N_EXPERTS`, `HDR_TOP_K`, nové příznaky `HDR_FLAGS` pro `Q4_0`, `NORM_TOPK_PROB`, `MOE`, `LM_HEAD_Q8`, `EMB_Q8`, `KV_FP16`), oddělený `lm_head`, FP16 KV-cache (`vcvtps2ph`), MoE router + top-k expert SwiGLU dispatch.
    - Přidány skripty `llm.asm/scripts/export_moe_q4.py` (čistě NumPy streamovací exportér) a `llm.asm/scripts/verify_moe_ref.py` (syntetický referenční verifikátor).
12. **ISA audit, matematické a MoE testy & 2-socket NUMA baseline (`Qwen3-0.6B`):**
    - `objdump -d` audit potvrdil `0` AVX2/FMA instrukcí (`AVX1=1`).
    - `scripts/test_math.py`: VŠE PROŠLO (`dequant_row_q4_0 = 0.000e+00`, `matmul_q4_0 = 0.000e+00`, `dot_f32_f16 = 3.037e-06`, `saxpy_f32_f16 = 0.000e+00`, `matmul_f32_range = 1.907e-06`).
    - `scripts/verify_moe_ref.py`: VŠE PROŠLO (`1T vs 12T max_abs_diff = 0.0`, `cos = 0.9999795` vs Quantized Ref, `8/8` greedy shoda, `cos = 0.9987612` vs Unquantized FP32 Ref).
    - Baseline 2-socket NUMA test na `Qwen3-0.6B` NVDIMM: boot `194.66 ms`, `12/12` jader, `numa_maps` `N0=81920 N1=81920` (50/50), decode `16.26 tok/s`, prefill `22.12 tok/s`.
13. **Úložiště na hostu, export `Qwen/Qwen3-30B-A3B` & nasazení Proxmox VE VM `252` (`asm-llm-30b-moe`):**
    - Vytvořen 24 GiB thin LV `pve/aios-models` připojený do `/mnt/aios-models`; model `Qwen/Qwen3-30B-A3B` vyexportován ze všech 16 BF16 shardů / 18 867 tenzorů za `4977.43 s` do `/mnt/aios-models/qwen3-30b-a3b-q4_0.asmbin` (`17 540 579 328` bajtů = `16 728.00 MiB`, zarovnáno na 2 MiB; `Q4_0` attn/128 expertů, `Q8_0` embed & oddělený `lm_head`, FP32 routery, FP16 KV-cache, `max_seq=40960`).
    - Sestaveno tenké BIOS+UEFI ISO `/var/lib/vz/template/iso/asm-llm-30b-os.iso` (`20 MiB`, `ctx=40960 think=0`).
    - Vytvořena a spuštěna VM `252` (`asm-llm-30b-moe`, paralelně vedle nedotčené VM `250`): 12 fyzických jader (`2 sockety × 6 jader`, `--numa 1`), 8 GiB RAM (`4096M` na Node 0 + `4096M` na Node 1), NVDIMM `nv0` na fyzické adrese `0x400000000` (`memory-backend-file`, `host-nodes=0-1,policy=interleave,share=off,prealloc=on,prealloc-threads=12`).
    - Přidán spouštěč `aios-30b.ps1` (volá `aios.ps1 --vmid 252`) a práh auto-clear v `cli/aios_cli/app.py` upraven na `0.55 * ctx_max`.
14. **Živé ověření VM `252`, CLI testy & úklid:**
    - Na VM `252` ověřeno: boot `2122.01 ms` (`ctx=40960`, `Arena: 3846 MiB`; `308.15 ms` při `ctx=8192` / `Arena: 770 MiB`), `12/12` jader, `numa_maps` přesné rozdělení 50/50 (`N0=2141184 N1=2141184`), **prefill `5.19–6.05 tok/s`, decode `4.93–5.20 tok/s`**, koherentní český výstup a čisté jednozáběrové `<tool_call>` `write_file` přes `aios-cli`.
    - `pytest cli/tests`: `41 passed`.
    - Dočasný build kontejner `CT 251` zastaven a odstraněn (`--purge`).
15. **Úsporný `hlt` + APIC Timer/Wake IPI idle režim (`4db95df`) & CLI model banner (`3183cc0`)**:
    - V `boot.asm`, `os_constants.inc`, `smp.asm`, `drivers.asm` a `kernel.asm` rozšířena 64bitová IDT na 256 vektorů, přemapován a zamaskován 8259 PIC, zkalibrován Local APIC timer (`2 ms` one-shot) a přidán Broadcast Wake IPI (`0x40`) pro spící AP jádra v `hlt`.
    - Sestaveny a nasazeny aktualizované BIOS+UEFI ISO obrazy `asm-llm-30b-os.iso` (`20 MiB`) a `asm-llm-os.iso` (`634 MiB`) přes dočasný `CT 251` (`--purge`).
    - Na VM `252` (`ctx=40960`, `Boot: 2073.91 ms`) naměřeno snížení idle CPU z `~1188 %` na **`3.67 %` celkem (`0.31 %` na vCPU)** před i po inferenci, přitom živé generování zůstalo na plném výkonu (**`5.78 tok/s` prefill, `5.28 tok/s` decode**).
    - V `cli/aios_cli/app.py` doplněno zobrazení modelu podle VMID (`VM 252` = `Qwen3-30B-A3B MoE Q4_0`, `ctx 0/40960`).
16. **Oprava limitu generovaných tokenů (`2048`) a `/copy code` pro neuzavřené bloky**:
    - V `llm.asm/02-baremetal-os/kernel.asm` zvýšena výchozí hodnota `opt_max_tok` ze `128` na `2048` a nasazena do `asm-llm-30b-os.iso` (`ctx=40960 max_tokens=2048 think=0`).
    - V `cli/aios_cli/markdown_view.py` rozšířen regex `_CODE_BLOCK_RE` (`(?:```|\Z)`), aby `/copy code` extrahovalo i případně oříznutý code blok; doplněn unit test v `cli/tests/test_cli.py` (`41 passed`).
    - Živě ověřeno na VM `252`: kompletní Python skript pro Mandelbrotovu množinu (`547` decode tokenů při `5.27 tok/s`, `ctx=0/40960` po vyčištění).
17. **Bezblikový append-only streaming, `/render` a indexované `/copy code [n]` v `aios-cli`:**
    - V `cli/aios_cli/markdown_view.py` přidán `AppendOnlyStreamRenderer` se stavovým automatem (`prose` / `think` / `code`), jednořádkovým indikátorem čekání (`\r\x1b[2K`), držením neúplných `<think>`/`</think>`/```` ``` ````/`:shortcode:` prefixů, oddělovači code bloků a zachováním dosavadního `render_turn_group`.
    - V `cli/aios_cli/app.py` nahrazeno `rich.live.Live` za `AppendOnlyStreamRenderer`, přidán příkaz `/render` (`last_think` + `last_answer`) a rozšířeno `/copy [code [n]]` (`n=0` poslední blok, `n=1` předposlední…).
    - Přidány unit testy do `cli/tests/test_cli.py` (`47 passed` v `pytest cli/tests`) včetně ochrany proti úniku neúplného sériového echa/telemetrie při streamingu.
18. **Aktuální cesta vpravo ve statusbaru & `/copy code [n|all|*] [soubor]` (`cli/aios_cli/app.py`, `cli/tests/test_cli.py`)**:
    - Do `_bottom_toolbar` doplněna aktuální pracovní cesta (`tool_executor.cwd`) zarovnaná doprava s chytrým ořezem zleva (`…`) na užších terminálech.
    - `/copy code` nyní podporuje index od konce (`n`), všechny bloky (`all` / `*`) i volitelné uložení vybraného bloku/bloků přímo do souboru relativně vůči aktuálnímu `cwd`.
19. **Idle sériový timeout & automatický `/render` po odpovědi (`cli/aios_cli/transport.py`, `app.py`, `__main__.py`)**:
    - V `_build_remote_relay_script` přepnut pevný `120s` celkový timeout na `idle_timeout` (`120s` bez nových bajtů, resetovaný každým příchozím chunkem, max celkový strop `1800s`), doplněny CLI přepínače `--timeout` a `--no-auto-render`.
    - Automatický `/render` (`Rich Markdown` po dokončení streamu) zapnut jako výchozí (`MD+R` ve statusbaru) s přepínáním přes `/render on|off` (`48 passed` v `pytest cli/tests`).
20. **Živé přepínání vzorkování `/temp`, `/topp`, `/seed` (`llm.asm/02-baremetal-os/kernel.asm` + `aios-cli`)**:
    - Do bare-metal kernelu přidán `str_prefix_cmd` a živé REPL příkazy `/temp [float]` (`>= 0`), `/topp [float]` (`[0.01, 1.0]`) a `/seed [u64|random]` (přes `rdtsc`) bez nutnosti restartu VM; nasazeno do obou ISO (`asm-llm-30b-os.iso` i `asm-llm-os.iso`).
    - V `aios-cli` doplněny příkazy, `--temp`/`--topp`/`--seed` přepínače, zobrazení v `/status` a statusbaru (`T:...` při `temp > 0`), prošlo `49 passed` v `pytest cli/tests` a živě ověřeny rozdílné výstupy na VM `252` s `temp=0.7 topp=0.9 seed=random`.
21. **GitHub fork [`fila73/llm.asm`](https://github.com/fila73/llm.asm) (`alesha-pro/llm.asm` @ `48feccbfd`)**:
    - Vytvořen veřejný GitHub fork `https://github.com/fila73/llm.asm` nad upstream commitem `48feccbfd57cb669440f31ff64958d95bb8b848e` s čistým root layoutem na větvi `main` (zachovávajícím upstream historii + `cli/`, `docs/`, `aios*.ps1`, `README*.md`).
22. **Automatický bootstrap při prvním spuštění & přenositelnost (`aios.ps1`, `aios-wt.ps1`, `cli/aios_cli/font_setup.py`)**:
    - `aios.ps1` při chybějícím `cli\.venv` automaticky vyhledá Python >= 3.11, vytvoří virtualenv, nainstaluje `aios-cli` a při absenci `ObelMono*.ttf` spustí `aios_cli.font_setup` (nefatálně při offline selhání; kompatibilní s PowerShell 5.1 i 7).
    - `font_setup.py` dynamicky odvozuje kořen repozitáře (`_default_repo_root`) i dostupný shell (`pwsh.exe`/`powershell.exe`) místo pevných cest; přidán unit test (`50 passed` v `pytest cli/tests`) i izolovaný smoke test `aios-30b.ps1 --help` bez `.venv`.
23. **Windows Terminal `.cmd` spouštěč & výchozí VM `252` (`aios-wt.cmd`, `aios-wt.ps1`)**:
    - Vytvořen klikací spouštěč `aios-wt.cmd` (CRLF ASCII bez BOM, obchází `ExecutionPolicy` přes `-ExecutionPolicy Bypass`, preferuje `pwsh.exe` se zálohou na `powershell.exe`) volající `aios-wt.ps1`.
    - `aios-wt.ps1` nyní výchozím nastavením spouští VM `252` (`--vmid 252`), přepíná na VM `250` přes `--250` / `-250` / `/250` (nebo explicitní `--vmid 250`), předává `-ExecutionPolicy Bypass` vnořenému `aios.ps1` a volá `wt.exe` přes `&` místo `Start-Process` (zachovává uvozovky kolem argumentů s mezerami); přidány unit testy (`51 passed` v `pytest cli/tests`).
