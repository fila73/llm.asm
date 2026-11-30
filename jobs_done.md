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
   - `python3 llm.asm/scripts/test_math.py` na reálném CPU Xeon E5-2420 v2 prošel všechny testy (chyba `< 5e-7`, RoPE `< 5e-14`).
   - Stažen `Qwen/Qwen3-0.6B`, vyexportován do `.asmbin` v2 (`613.66 MiB`, FP16 škály).
   - `llm.asm/scripts/verify_ref.py` potvrdil `32/32` greedy shodu s NumPy Q8_0 referencí (`cosine = 0.999698521`) a `1T` vs `8T` bitovou shodu.
   - Vytvořeno hybridní BIOS+UEFI ISO `asm-llm-os.iso` (`634 MiB`) a uloženo do `/var/lib/vz/template/iso/asm-llm-os.iso`.
4. **KVM SMP benchmark & vyřešení pomalého IDE PIO bootu:**
   - Benchmark `1..16` vCPU pod KVM (`-m 3G`) potvrdil bitově shodný výstup na všech jádrech, nejvyšší výkon při **6 jádrech** (`11.42 tok/s` decode, 1 NUMA socket).
   - Diagnostikován pomalý boot z emulovaného IDE CD-ROM (>90 s kvůli 16bit PIO čtení 614 MiB modelu) -> přepnuto na **VirtIO-SCSI CD-ROM (DMA)**, kde ISO bootuje do `asm-llm>` za **13.29 s** (jádro za `~192 ms`).
5. **Nasazení Proxmox VE VM `250` (`asm-llm-os`) & úklid:**
   - Vytvořena a spuštěna bezdisková VM `250` (`0.00 GB` disk, `6` jader, `3072 MiB` RAM, `--balloon 0`, `--cpu host`, `virtio-scsi-pci`, `vga std`, `serial0 socket`).
   - Ověřena živá sériová konzole (`/bench`: `11.92 tok/s` decode; prompt o hlavním městě ČR: `"The capital of the Czech Republic is Prague."`, `12.33 tok/s`; `/clear` -> `ctx=0/2048`).
   - Odstraněn dočasný kontejner `CT 251` i dočasné soubory v `/tmp` na `10.0.1.63`.
6. **Oprava `\r\n` na COM1 & technická studie:**
   - Opraveno `serial_putc` v `llm.asm/02-baremetal-os/drivers.asm` (emituje `\r\n` pro raw terminály jako `qm terminal` ve Windows Terminálu), ISO přebuilděno a znovu nasazeno na VM `250`.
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
   - `llm.asm/02-baremetal-os/boot.asm`: Přidáno `1 GiB` huge-page mapování (`CPUID 0x80000001` EDX bit 26 `PDPE1GB`) pro `4..512 GiB` (`pdpt_table[4..511]`, příznaky `0x83`) při zachování `2 MiB` stránek (`0..4 GiB`, UC `0x9B` na `0xFE000000..0xFFFFFFFF`).
   - `llm.asm/02-baremetal-os/runtime.asm`: 64bitová inicializace E820/areny akceptující paměť `>= 0x100000000` (do `512 GiB`) při zachování PCI/APIC MMIO okna `[0xF0000000, 0x100000000)`; podpora hex `0x...` v `parse_u64`.
   - `llm.asm/02-baremetal-os/smp.asm`: Generický `acpi_find_table` (strop `512 GiB`), `acpi_find_nvdimm` parsující ACPI `"NFIT"` SPA Range Type 0 s Persistent Memory GUID (`66F0D379-B4F3-4074-AC43-0D3318B78CDB`), `500 ms` timeout čekání na start AP jader a explicitní `tp_job_type` dispatch (`TP_JOB_Q8_0`, `TP_JOB_Q4_0`, `TP_JOB_GQA`, `TP_JOB_F32`).
   - `llm.asm/02-baremetal-os/kernel.asm`, `llm.asm/scripts/mkiso.sh`, `Makefile`: Podpora `model_addr=`/`model_size=`, řetězec načítání `Multiboot -> model_addr -> ACPI NFIT NVDIMM`, dynamický banner (`n_layers`, `Q4_0`/`Q8_0`, `MoE`, `ctx`), tenké ISO `MODEL_BIN=none` a cíl `os-run-nvdimm`.
10. **AVX1+SSSE3+F16C `Q4_0` kernely, FP16 KV-cache & MoE top-k (`llm.asm/`, commit `f7072b5`):**
    - `llm.asm/shared/matmul.asm`, `llm.asm/shared/math.asm`, `llm.asm/shared/threads.asm`: Implementováno `matmul_q4_0_range` (per-row split `Q4_0` + FP16 škály, 4-row register-blocked + `q8_xsum` offset), `dequant_row_q4_0`, FP16 KV-cache `dot_f32_f16_avx2` & `saxpy_f32_f16_avx2`, FP32 `matmul_f32_range` a `moe_topk_select` (včetně `norm_topk_prob`).
11. **`.asmbin` v3, oddělený `lm_head`, FP16 KV-cache, MoE dispatch & nástroje (`llm.asm/`, commit `73df004`):**
    - `llm.asm/shared/constants.inc`, `llm.asm/shared/transformer.asm`: 128bajtová hlavička v3 (`HDR_OFF_LM_HEAD`, `HDR_N_EXPERTS`, `HDR_TOP_K`, nové příznaky `HDR_FLAGS` pro `Q4_0`, `NORM_TOPK_PROB`, `MOE`, `LM_HEAD_Q8`, `EMB_Q8`, `KV_FP16`), oddělený `lm_head`, FP16 KV-cache (`vcvtps2ph`), MoE router + top-k expert SwiGLU dispatch.
    - Přidány skripty `llm.asm/scripts/export_moe_q4.py` (čistě NumPy streamovací exportér) a `llm.asm/scripts/verify_moe_ref.py` (syntetický referenční verifikátor).
12. **ISA audit, matematické a MoE testy & 2-socket NUMA baseline (`Qwen3-0.6B`):**
    - `objdump -d` audit potvrdil `0` AVX2/FMA instrukcí (`AVX1=1`).
    - `llm.asm/scripts/test_math.py`: VŠE PROŠLO (`dequant_row_q4_0 = 0.000e+00`, `matmul_q4_0 = 0.000e+00`, `dot_f32_f16 = 3.037e-06`, `saxpy_f32_f16 = 0.000e+00`, `matmul_f32_range = 1.907e-06`).
    - `llm.asm/scripts/verify_moe_ref.py`: VŠE PROŠLO (`1T vs 12T max_abs_diff = 0.0`, `cos = 0.9999795` vs Quantized Ref, `8/8` greedy shoda, `cos = 0.9987612` vs Unquantized FP32 Ref).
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
24. **Nativní `/system` prompt, `Instruct-2507` (VM `252`), `Coder-30B` (VM `253`), kooperace v `aios-cli` & Superman `235B` přepínač (`237cab8`, `c4a86aa`, `dbb0600`, `c9c7605`)**:
    - Do bare-metal OS přidán nativní `/system` prompt (`TOK_SYSTEM = 8948`, cmdline `sys="..."`, REPL `/system`, `/system off`, `/system <text>` zachovaný i přes `/clear`) a podpora `OS_THINK=1` v `Makefile` (`asm-llm-30b-os.iso` `20M` s `ctx=40960 max_tokens=2048 think=1`, `asm-llm-os.iso` `634M` s `think=0`).
    - Paralelizovaný streamovaný exportér `export_moe_q4.py` (`--workers 8 --tmp-dir` + 1-shard prefetch); thin LV `pve/aios-models` rozšířeno na `110 GiB`, starý `qwen3-30b-a3b-q4_0.asmbin` odstraněn.
    - Nasazena VM `252` (`asm-llm-30b-instruct`, `Qwen/Qwen3-30B-A3B-Instruct-2507` `Q4_0`): `17 540 579 328` B (`16 728.00 MiB`, export `4609.36 s`) -> `/mnt/aios-models/qwen3-30b-a3b-instruct-2507-q4_0.asmbin`, `12` jader (`2×6` NUMA), `8192 MiB` RAM + NVDIMM, `ctx=40960`, `Arena: 3846 MiB`, boot `1429.08 ms`, `numa_maps` 50/50 (`N0=2141184 N1=2141184`), `/bench` prefill **`6.46 tok/s`**, decode **`5.46 tok/s`**, stručný český `/system` výstup bez `<think>` a výplní, idle CPU **`4.0%`**.
    - Nasazena VM `253` (`asm-llm-30b-coder`, `Qwen/Qwen3-Coder-30B-A3B-Instruct` `Q4_0`): `17 540 579 328` B (`16 728.00 MiB`, export `4516.46 s`) -> `/mnt/aios-models/qwen3-coder-30b-a3b-q4_0.asmbin`, `12` jader (`2×6` NUMA), `8192 MiB` RAM + NVDIMM, `ctx=40960`, `Arena: 3846 MiB`, boot `2083.62 ms`, `numa_maps` 50/50 (`N0=2141184 N1=2141184`), `/bench` prefill **`5.77 tok/s`**, decode **`5.46 tok/s`**, živé `read_file` `<tool_call>` + `query_peer_vm` (`6.59 tok/s` prefill, `5.25 tok/s` decode) + `ask_vm("coder", ...)` prošlo, idle CPU **`4.0%`**.
    - V `aios-cli` přidán `vm_registry.py` (`250`, `252`, `253`, `254`, `255` + `DEFAULT_SYSTEM_PROMPT`), `--system` / `--no-system` / `/system [text|default|off]`, `/vm [list|id|alias]`, `@<alias> <prompt>`, `ask_vm` / `ask_coder` (`/coop on|off`, `--no-coop`), `/delegate`, `/review`, Proxmox přepínač `/mode [status|trio|superman]` (`--mode trio|superman`, `ProxmoxController.start_vm` s `--timeout 300`), zkratky `aios-wt.ps1` (`--250`, `--252`/`--chat`, `--253`/`--coder`, `--254`/`--next`, `--255`/`--superman`) a připravený nasazovací skript `scripts/deploy_superman_235b.sh` pro `VM 255` (`Qwen/Qwen3-235B-A22B-Instruct-2507` na thin poolu `jedna`).
25. **`.asmbin` v4 `Qwen3-Next-80B-A3B-Instruct` Gated DeltaNet + VM `254` živé Trio ověření & úklid (`23bedf2`, `57a728b`):**
    - Navržena a implementována specifikace `.asmbin` v4 (`docs/qwen3_next_v4_spec.md`, `256`-bajtová hlavička, `layer_offsets`, `layer_types`, `HDR_FLAG_RMSNORM_PREADDED=4096`), AVX1+SSSE3+F16C Gated DeltaNet (`36L`), Gated Full Attention (`12L`, `partial_rotary_factor=0.25` `64/256`, `head_dim=256`, FP16 KV-cache pouze na full-attn vrstvách), `512`-expertní MoE (`top_k=10`, `norm_topk_prob=1`) + `shared_expert` (`shared_expert_gate` sigmoid) a `model_reset_state()` napojený na `/clear` (nuluje `conv_state` + `recurrent_state`).
    - ISA audit `objdump -d`: `0` AVX2/FMA instrukcí (`AVX1=1`); `test_math.py`: VŠE PROŠLO; `verify_moe_ref.py`: VŠE PROŠLO (`1T vs 8T max_abs_diff = 0.0`, `cos = 0.9999795`, `8/8` greedy); `verify_qwen3_next_ref.py`: `cos = 0.9999821` (`FAST_Q8=1`) / `1.0000000` (`FAST_Q8=0`), `1T vs 12T max_abs_diff = 0.0`, greedy `8/8`, multi-turn + `/clear` reset stavu prošel.
    - Exportér `export_qwen3_next_q4.py` zmapoval `74 391` aktivních tenzorů (`75 944` celkem přes `41` shardů, `1 553` `mtp.*` ignorováno, syntetická 2-shard parita `cos = 0.9999771`, `8/8` greedy) a vyexportoval `/mnt/aios-models/qwen3-next-80b-a3b-q4_0.asmbin` (`45 334 134 784` B = `43 234.00 MiB` = `42.2207 GiB` za `12280.37 s`); sestaveno tenké ISO `asm-llm-next-80b-os.iso` (`20M`, `ctx=40960 max_tokens=2048 think=1`).
    - Nasazena a ověřena VM `254` (`asm-llm-next-80b`): `12` jader (`2×6` NUMA), `8192 MiB` RAM (`maxmem=64G`) + NVDIMM, `ctx=40960`, `Arena: 1039 MiB`, boot **`615.60 ms`**, `numa_maps` 50/50 (`N0=5533952 N1=5533952`), `/bench` prefill **`4.22 tok/s`**, decode **`4.05 tok/s`**, český `/system` (`prefill 4.71 tok/s`, `decode 4.13 tok/s`) + anglické uvažování (`prefill 4.65 tok/s`, `decode 4.07 tok/s`), multi-turn (`AURORA-74`) + `/clear` (`Paris`), `ask_vm("next", ...)` -> `391`, idle CPU **`3.0%`**.
    - Všechny 3 Trio VM (`252`, `253`, `254`) běží současně vedle `105` & `106` s `88 GiB` dostupné RAM (`27Gi` free + `62Gi` buff/cache); na `pve/aios-models` (`110 GiB` / `109 GiB` ext4) je `75 GiB` obsazeno / `29 GiB` volných, `/mnt/aios-models/.tmp` a `CT 251` vyčištěny a odstraněny; `pytest cli/tests`: **`59 passed`**.

## 2026-11-30 — Trio v2: deterministický `/trio`, 16 KiB sériové řádky & oprava `deploy_superman_235b.sh`

26. **Deterministický pipeline `/trio <úkol>` + `--trio` (Wave 1.3, `283392f`):**
    - Nový modul `cli/aios_cli/trio.py` (`TrioPipeline`, `TrioRunResult`, `extract_python_files_from_response`, `review_has_critical_issues`), příkaz `/trio` v `app.py` a přepínač `--trio TASK` v `__main__.py` (exit code `0` jen při úspěšném závěrečném `pytest`).
    - Kroky: `254` napíše `spec.md` -> `253` napíše `solution.py` + `test_solution.py` (omezená `scratch/` tool smyčka, fallback extrakce z code bloků) -> lokální `pytest` (`0` tokenů, max `2` opravné iterace) -> `254` review `review.md` s `VERDICT: CRITICAL|OK` (max `1` opravný průchod) -> český souhrn s klikacími odkazy. Artefakty v `scratch/YYYYMMDD_HHMMSS_<slug>/`.
27. **OS přijímá 16 KiB sériové řádky (Wave 2.1, `4c3d90f`):**
    - `LINE_BUF_SIZE` `1024 -> 16384` (`llm.asm/02-baremetal-os/os_constants.inc:92`), `MAX_PROMPT_TOKENS` `8192 -> 20480` (`llm.asm/shared/constants.inc:130`); `console_readline` odkládá `vga_update_cursor`, dokud není RX FIFO prázdné (příznak `rl_cursor_dirty`).
    - Build v dočasném `CT 251` (`make AVX1=1 FAST_Q8=1`): ISA audit `0` AVX2 / `0` FMA v `asm-llm-os.elf` i `asm-llm`; `test_math.py`, `verify_moe_ref.py`, `verify_qwen3_next_ref.py` prošly. Jedno tenké ISO (`20 301 824 B`, sha256 `f13ff70a…7f1bc2`) nasazeno jako `asm-llm-30b-os.iso` i `asm-llm-next-80b-os.iso`; staré ISO zálohována v `/mnt/aios-models/iso-backup-pre16k/` na hostu; `CT 251` zničen (`--purge`, `pct list` čistý).
    - Bufer systémového promptu v OS zůstává `1024 B` (`/system` je omezen na `1023 B`).
28. **Dávkovaný relay sériové linky & odvozené rozpočty v CLI (Wave 2.2, `61c1ecd`):**
    - `SERIAL_MAX_BYTES = 16383` (`cli/aios_cli/transport.py`), relay posílá po `64 B` chuncích s vyprazdňováním echa přes `select`, okno `256 B` bez echa a `10 s` timeout při zaseknutém echu -> chyba; odvozené rozpočty `PEER_PROMPT_BYTES = SERIAL_MAX_BYTES - 512` (`tools.py`) a `TRIO_PROMPT_BYTES = SERIAL_MAX_BYTES - 1024` (`trio.py`); toolbar ukazuje `B/16383`.
    - `cli\.venv\Scripts\python.exe -m pytest cli/tests`: **`80 passed`**.
29. **Restart Trio VM a živé ověření (`252`, `253`, `254`):**
    - VM `252`, `253`, `254` restartovány postupně na nové ISO: paměť modelu prokládaná 50/50 mezi NUMA uzly na všech třech, idle CPU `3.6–3.8 %`.
    - **Živý 8+ KiB canary na VM `252`:** jediný prompt `9490 B` (kódové slovo na úplném začátku i konci, `117` výplňových vět); model odpověděl `ZEBRA-7741 QUOKKA-3082 117` — bez ořezu. Prefill `1950 tok` při `5.55 tok/s`, decode `3.98 tok/s`, celkem `359.67 s`.
    - **Živý `--trio` test** (`is_prime(n)`, `--vmid 252`, peery `253`/`254`): exit code `0`, `15 min 40 s`, artefakty `spec.md`, `solution.py`, `test_solution.py`, `review.md` v `scratch/20261130_071904_…/`, závěrečný `pytest: 1 passed`; `solution.py` navíc ověřen proti referenci pro `n` v `[-50, 5000)`. Pozorování: (a) `253` nevyslal `write_file` tool calls, soubory vznikly z fallbacku na code bloky; (b) review `254` začalo `VERDICT: CRITICAL`, ale jeho vlastní úvaha pak shledala kód správným — falešně pozitivní verdikt stál jeden zbytečný opravný průchod `253`; (c) coder vytvořil jedinou testovací funkci.
30. **Oprava `scripts/deploy_superman_235b.sh` (Wave 2.3 krok 1, `fa41640`, `2c4543e`):**
    - Opraveno (LF): `--out`, `${MOUNT_DIR}/.tmp` + `--tmp-dir`, `--scsihw virtio-scsi-pci --scsi0 …,media=cdrom`, `--boot order=scsi0`, `--balloon 0`, `--memory 12288` (`6144 MiB` na NUMA uzel, QEMU `-m 12288`), fallback přes `CT 251` s `EXIT` trapem při chybějícím numpy/requests (šablona `debian-12-standard_12.12-1`).
    - Ověřeno pouze `bash -n` + unit test; skript **nebyl spuštěn**, `VM 255` stále není provisionována.
31. **Dokončení `/trio`: doplňující dotaz na verdikt, mírnější parser, více testů od codera (`38c922d`):**
    - `parse_review_verdict`: řádek jako `VERDICT: OK, no critical issues` se počítá podle prvního slova; ozvěna šablony je jen výčet obou možností vedle sebe. Nový `_confirm_verdict` (`cli/aios_cli/trio.py`): nejvýše jeden doplňující dotaz na `254` při chybějícím verdiktu nebo při `CRITICAL` s procházejícím `pytest` (žádá konkrétní vstup se špatným výsledkem); `CRITICAL` se bere zpět jen výslovným `OK`, odpověď se připojí do `review.md`. Zadání pro `253` žádá nejméně `4` funkce `test_`.
    - `pytest cli/tests`: **`157 passed`**. Živý `--trio` (`is_leap_year`, `--vmid 252`): exit `0`, `6 min 39 s`, `pytest: 4 passed`, `4` testovací funkce, review skončilo `VERDICT: OK` na posledním řádku bez opravného průchodu. Doplňující dotaz se v živém běhu nespustil (ověřen jen unit testy); `253` opět nepoužil `write_file`, soubory vznikly ze záložní extrakce z bloků kódu.
32. **Přestavba a nasazení ISO s opravami OS z auditu (zdroj `49569f1`):**
    - Build v dočasném `CT 251` (`make os AVX1=1 FAST_Q8=1`, bez chyb), ISA audit `objdump`: `0` FMA, žádné AVX2 instrukce. Tenké ISO `20 301 824 B`, sha256 `a299b6e4…534384`, stejná příkazová řádka jádra jako dřív (`ctx=40960 max_tokens=2048 think=1`), nasazeno jako `asm-llm-30b-os.iso` i `asm-llm-next-80b-os.iso`; předchozí ISO zálohována v `/mnt/aios-models/iso-backup-pre-sysbuf/`; `CT 251` zničen (`--purge`).
    - VM `252`, `253`, `254` restartovány postupně, každá odpověděla na `--once` dotaz. Na VM `252` ověřen bufer `/system`: systémový prompt `3026 B` s kódovým slovem na konci -> odpověď `QUOKKA-3082` (prefill `685 tok` při `6.36 tok/s`). Neověřeno: sériový výpis bootu a časy bootu, `/system` jen na `252`, ostatní opravy z auditu (ořez dlouhého promptu, clamp `max_tokens`, kontroly hlavičky) na reálných modelech netestovány.
