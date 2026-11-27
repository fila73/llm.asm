# Nice to Have (Budoucí vylepšení)

- [x] **Rozšíření paměťové mapy nad 4 GiB v `boot.asm` a `runtime.asm` (Hotovo v `6bd359b`):**
  - Viz podrobná technická analýza a odhady výkonu v [docs/memory_and_scaling_study.md](docs/memory_and_scaling_study.md).
  - Implementováno mapování `4..512 GiB` pomocí `1 GiB` huge pages (`PDPE1GB`, `pdpt_table[4..511]`, příznaky `0x83`) při zachování PCI/APIC MMIO okna `[0xF0000000, 0x100000000)` a 64bitového E820/arena alokátoru v `runtime.asm` + ACPI NFIT NVDIMM loaderu v `smp.asm`.
  - Nasazeno na VM `252` (`8 GiB` RAM + `16 728.00 MiB` NVDIMM pro `Qwen/Qwen3-30B-A3B` MoE `Q4_0`, plný nativní kontext `ctx=40960`).
- [x] **2-socket NUMA paralelismus & `Q4_0` pro dual-socket Xeon E5-2420 v2 (Hotovo v `6bd359b`, `f7072b5`, `73df004`, `4db95df`):**
  - Na dual-socket serveru bylo `6` jader (1 socket) na VM `250` dříve rychlejší než `12` jader (`11.4–12.3 tok/s` vs `10.27 tok/s`) bez NUMA vazby a prokládání.
  - S 2-socket NUMA topologií (`2 sockety × 6 jader`, `--numa 1`), Node-bound RAM (`4096M` + `4096M`) a prokládaným NVDIMM (`host-nodes=0-1,policy=interleave`, `numa_maps` 50/50) dosahuje `12/12` jader **`16.26 tok/s` decode / `22.12 tok/s` prefill** na `Qwen3-0.6B` NVDIMM a **`4.93–5.28 tok/s` decode / `5.19–6.05 tok/s` prefill** na `Qwen/Qwen3-30B-A3B` MoE `Q4_0` (VM `252`), přičemž v idle díky `hlt` + APIC IRQ/IPI (`4db95df`) klesá CPU na **`3.67 %` celkem (`0.31 %` na vCPU)**.
- [ ] **Replikace vah po NUMA uzlech / pinning vláken na lokální socket (volitelné):**
  - Pokud by bylo potřeba dále snižovat QPI provoz nad rámec 50/50 interleaved NVDIMM (např. při menších hustých modelech nebo pro sdílené attention/router váhy).
- [ ] **Upstream PR / fix pro `scripts/mkiso.sh` + `CRLF` ochranu:**
  - `.gitattributes` s `eol=lf` už chrání naše lokální repo při práci na Windows.
- [ ] **Přepnutí `vm-250` / `vm-252` na `onboot: 1` (volitelné):**
  - Pokud mají bare-metal LLM VM startovat automaticky po rebootu Proxmoxu, stačí spustit `qm set 250 --onboot 1` / `qm set 252 --onboot 1`.
