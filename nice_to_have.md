# Nice to Have (Budoucí vylepšení)

- **Rozšíření paměťové mapy nad 4 GiB v `boot.asm` a `runtime.asm`:**
  - Viz podrobná technická analýza a odhady výkonu v [docs/memory_and_scaling_study.md](docs/memory_and_scaling_study.md).
  - Aktuálně `boot.asm` mapuje identity huge-page tabulkami jen prvních `4 GiB` (`0..4 GiB`) a `runtime.asm` omezuje alokátor pod `0xF0000000` (efektivně max `3 GiB` RAM na QEMU `pc` kvůli PCI MMIO oknu).
  - Rozšíření na 64bitové stránkování pro např. `8–64 GiB` by umožnilo spouštět větší kvantované modely nebo výrazně delší kontext (`ctx=16384+`).
- **NUMA-aware SMP paralelismus pro dual-socket Xeon E5-2420 v2:**
  - Na dual-socket serveru dosahuje `6` jader (1 socket) vyšší propustnosti (`11.4–12.3 tok/s`) než `12` jader (`10.27 tok/s`) kvůli latenci QPI mezi sockety při sdílení vah a bariéry. Pinning vláken / replikace dat po NUMA uzlech by mohla odemknout škálování i na všech 12 fyzických jader.
- **Upstream PR / fix pro `scripts/mkiso.sh` + `CRLF` ochranu:**
  - `.gitattributes` s `eol=lf` už chrání naše lokální repo při práci na Windows.
- **Přepnutí `vm-250` na `onboot: 1` (volitelné):**
  - Pokud má bare-metal LLM VM startovat automaticky po rebootu Proxmoxu, stačí spustit `qm set 250 --onboot 1`.
