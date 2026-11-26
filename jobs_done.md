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
