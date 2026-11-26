# Studie využití větší RAM, delšího kontextu a větších modelů na `10.0.1.63`

Tato studie analyzuje přesná omezení současného bare-metal OS (`llm.asm` / `02-baremetal-os` s naším portem `AVX1=1`), hardware serveru `10.0.1.63` (`sarkastic`) a navrhuje konkrétní kroky od úprav v řádu desítek řádků assembleru až po podporu velkých modelů (`Qwen3-4B/8B/14B` i `30B-A3B` MoE) včetně odhadů rychlosti (`tok/s`).

---

## 1. Realita hardwaru `10.0.1.63` (`sarkastic`)

Naměřené parametry přímo na hostu:
- **CPU:** `2× Intel Xeon E5-2420 v2 @ 2.20 GHz` (Ivy Bridge-EN, LGA 1356)
  - 6 fyzických jader / 12 vláken na socket (**12 jader / 24 vláken celkem**), max turbo `2.70 GHz`
  - L3 cache: `15 MiB` na socket (`30 MiB` celkem)
  - Instrukční sady: `AVX` (AVX1), `F16C`, `SSE4.2`, `SSSE3`, `pdpe1gb` (1 GiB huge pages), `VMX`; **chybí AVX2 a FMA**
- **RAM:** `188 GiB` celkem (**`156 GiB` volných**), osazeno `12× 16 GiB ECC DDR3` (6× DIMM na socket = 2 DIMM na kanál přes 3 paměťové kanály).
  - **Kritický fakt z `dmidecode`:** moduly jsou `1067 MT/s`, ale kvůli osazení 2DPC běží na **`800 MT/s`**!
  - Teoretická špičková propustnost paměti:
    - **1 socket (3 kanály × 8 B × 0.8 GT/s):** **`19.2 GB/s`**
    - **2 sockety dohromady:** **`38.4 GB/s`**
- **Naměřená efektivní propustnost našeho AVX1 Q8_0 kernelu na `Qwen3-0.6B`:**
  - Model `Qwen3-0.6B` (`.asmbin` v2, FP16 škály) má `643.5 MB` (`613.66 MiB`). Při generování 1 tokenu se přečte ~`633.5 MB` vah (+ KV-cache).
  - Na VM `250` se 6 jádry (1 NUMA uzel) jsme naměřili **`11.92 tok/s`** (`/bench`) až **`12.33 tok/s`** → efektivní streamovací propustnost **`~7.55 GB/s`** (cca **39 %** teoretické špičky 1 socketu `19.2 GB/s`).
  - **Proč `6` jader porazilo `12` jader (`11.42` vs `10.27 tok/s`):** celá 3 GiB RAM VM ležela na jednom NUMA uzlu a při `12` vláknech si druhý socket sahal pro váhy přes QPI sběrnici a synchronizoval spin-bariéru mezi sockety.

> **Hlavní závěr:** Dekódování (decode) na CPU je **čistě omezeno propustností paměti (memory-bandwidth bound)**. Větší než 3 GiB RAM *sama o sobě* rychlost nezvýší — ale umožní delší kontext, větší modely a při rozprostření paměti přes oba NUMA sockety + 4bitové kvantizaci (`Q4_0`) dokáže výkon výrazně zvednout.

---

## 2. Kde jsou dnes limity v `02-baremetal-os`

| Vrstva | Aktuální limit | Soubor / místo v kódu | Co brání škálování |
|---|---|---|---|
| **Stránkování CPU** | Max **`4 GiB`** | [boot.asm](file:///c:/Users/filip/AntigravityProjects/AIOS/llm.asm/02-baremetal-os/boot.asm) | `pd_tables` mapuje jen `0..4 GiB` pomocí 2 MiB stránek; cokoli nad `4 GiB` způsobí `#PF`. |
| **Fyzický alokátor** | Max **`3.75 GiB`** (na `pc` **`~3 GiB`**) | [runtime.asm](file:///c:/Users/filip/AntigravityProjects/AIOS/llm.asm/02-baremetal-os/runtime.asm#L45-L116) | `mem_init` ořezává haldu na `< 0xF0000000`, QEMU `i440FX` má PCI MMIO od `0xC0000000` (`3 GiB`). |
| **Boot / Multiboot 1** | Model max **`~2.2–2.5 GiB`** | [boot.asm](file:///c:/Users/filip/AntigravityProjects/AIOS/llm.asm/02-baremetal-os/boot.asm), `mkiso.sh` | Multiboot 1 má 32bit `mod_start/mod_end`, GRUB načítá modul pod `3 GiB` PCI díru a ISO9660 má limit `4 GiB` na soubor. |
| **Šířka FFN (`Q8_MAX_K`)** | Max `K = 16384` | [matmul.asm](file:///c:/Users/filip/AntigravityProjects/AIOS/llm.asm/shared/matmul.asm) | Stačí do `Qwen3-8B` (`ff=12288`); pro `Qwen3-14B` (`ff=17408`) se musí zvýšit na `32768`. |
| **Vázané embeddingy** | `tie_word_embeddings = True` | [transformer.asm](file:///c:/Users/filip/AntigravityProjects/AIOS/llm.asm/shared/transformer.asm#L820), `export_weights.py` | `0.6B`, `1.7B` a `4B` mají `tied=True` (funguje bez změny); `8B`, `14B` a `30B-A3B` mají `tied=False` (nutný samostatný `lm_head` pointer). |
| **Délka promptu / generování** | `MAX_PROMPT_TOKENS = 8192` | [constants.inc](file:///c:/Users/filip/AntigravityProjects/AIOS/llm.asm/shared/constants.inc#L100-L101), `export_weights.py` | `export_weights.py` zapisuje default `HDR_MAX_SEQ_LEN = 4096`; pro delší kontext nutno exportovat `--max-seq-len 16384/32768` a zvětšit limity v `constants.inc`. |
| **KV-cache v FP32** | 4 B / prvek | [transformer.asm](file:///c:/Users/filip/AntigravityProjects/AIOS/llm.asm/shared/transformer.asm) | Zbytečně dvojnásobná spotřeba RAM i attention bandwidth oproti FP16 (Ivy Bridge má nativní `F16C`!). |
| **Sharded Safetensors** | 1 soubor `model.safetensors` | [export_weights.py](file:///c:/Users/filip/AntigravityProjects/AIOS/llm.asm/scripts/export_weights.py) | Modely `4B+` jsou rozdělené do více shardů (`model.safetensors.index.json`). |

---

## 3. Kolik paměti vyžaduje delší kontext (KV-cache)

Pro 1 token v kontextu zabere KV-cache v **FP32**:
$$\text{KV}_{\text{FP32}} = n_{\text{layers}} \times 2 \times n_{\text{kv\_heads}} \times \text{head\_dim} \times 4\text{ B}$$

| Kontext (`ctx`) | `0.6B / 1.7B` (`28L, 8KV`, 224 KiB/tok) | `4B / 8B` (`36L, 8KV`, 288 KiB/tok) | `30B-A3B MoE` (`48L, 4KV`, 192 KiB/tok) | `4B/8B` při **FP16 KV-cache** (poloviční!) |
|---:|---:|---:|---:|---:|
| `2 048` | `438 MiB` | `563 MiB` | `375 MiB` | `281 MiB` |
| `4 096` | `875 MiB` | `1.10 GiB` | `750 MiB` | `563 MiB` |
| `8 192` | `1.71 GiB` | `2.20 GiB` | `1.46 GiB` | `1.10 GiB` |
| `16 384` | `3.42 GiB` | `4.39 GiB` | `2.93 GiB` | `2.20 GiB` |
| `32 768` | `6.84 GiB` | `8.79 GiB` | `5.86 GiB` | `4.39 GiB` |
| `40 960` *(max Qwen3)* | `8.54 GiB` | `10.99 GiB` | `7.32 GiB` | `5.49 GiB` |

*(Pozn.: Při `ctx=32768` na `Qwen3-0.6B` přibude k samotným vahám ještě čtení ~`3–6 GiB/s` z KV-cache při attention, takže FP16 KV-cache přes instrukci `vcvtph2ps` zároveň zrychlí long-context dekódování.)*

---

## 4. Konkrétní návrh řešení po úrovních

### Úroveň 0 — Hned dnes (0 řádků kódu navíc)
1. **Delší kontext na stávající 3 GiB VM `250`:**
   - Exportovaný model už má `HDR_MAX_SEQ_LEN = 4096`. Stačí do GRUB cmdline přidat `ctx=4096` → celková spotřeba `~1.51 GiB` (pohodlně se vejde do `3072 MiB`).
   - S re-exportem `--max-seq-len 8192` a `ctx=8192` je celková spotřeba `~2.41 GiB` → pořád se vejde do současné `3 GiB` VM!
2. **`Qwen3-1.7B` (`Q8_0`, `tie=True`) bez úprav enginu:**
   - Model má `1.71 GiB` + `449 MiB` aréna (`ctx=2048`) = **`~2.16 GiB`** celkem! Vešel by se i do `3 GiB` ISO (jen je potřeba ověřit dostatečný prostor v low-RAM pro GRUB module pod `0xC0000000`, kde je použitelných ~`3.0 GiB`).

### Úroveň 1 — Odemknutí RAM nad 4 GiB pro obří kontext (~30 řádků ASM)
- **`boot.asm`:** Využít procesorem podporované **1 GiB huge pages (`pdpe1gb`)**. Do `pdpt_table[4..127]` zapsat `124` 64bitových položek (`phys_addr | 0x83`, krok `1 GiB`), čímž se namapuje **`0..128 GiB`** RAM bez alokace dalších tabulek (a oblast `0xFE000000..0xFFFFFFFF` pod 4 GiB zůstane 2 MiB stránkami s `UC` pro APIC).
- **`runtime.asm`:** V `mem_init` odstranit strop `0xF0000000` (přeskakovat pouze PCI díru `0xC0000000..0xFFFFFFFF` a upřednostnit největší region `>= 0x100000000`, tedy RAM nad 4 GiB).
- **`constants.inc` + `transformer.asm`:** Zvýšit `MAX_PROMPT_TOKENS` na `32768` a uložit KV-cache v **FP16** (`vcvtps2ph` / `vcvtph2ps`, nativní Ivy Bridge `F16C`).
- **Výsledek:** Plný kontext `ctx=32768–40960` i s velmi dlouhými chaty/dokumenty v `16–32 GiB` VM.

### Úroveň 2 — Zrychlení na 2×–3× (`2-socket NUMA` + `Q4_0` matmul)
Proč je to na `10.0.1.63` zásadní:
1. **Rozprostření přes oba NUMA sockety:**
   - Pokud dáme VM např. `--cores 12 --numa 1` (2 virtuální NUMA uzly po 6 jádrech spárované na `node 0` a `node 1` hosta) a v kernelu rozdělíme váhy nebo alespoň matici projekcí napůl mezi `node 0` a `node 1` (případně `memory` interleaved na hostu + thread pinning `0..5` na socket 0, `6..11` na socket 1), získáme přístup k propustnosti **obou** paměťových řadičů (`38.4 GB/s` teoreticky místo `19.2 GB/s`).
   - Reálný zisk i u čistého memory interleavingu přes oba sockety: cca **`1.6×–1.8×`** (`~12–13.5 GB/s` efektivně).
2. **`Q4_0` (4bitová kvantizace vah s FP16 škálami, blok 32):**
   - Každý blok 32 vah zabere `16 B` (nibbly) + `2 B` (FP16 škála) = **`18 B / 32 vah`** (`0.5625 B/param` oproti `1.0625 B/param` u Q8_0) → **`1.89×` méně přenesených dat z RAM**!
   - Na Ivy Bridge (`AVX1 + SSSE3`): rozbalení 16×4bit na 16×int8 se dělá přes `vpand` + `vpsrlw` + `vpshufb` (LUT 16 bajtů v XMM, 1 cyklus!), pak identický `vpmaddubsw` + `vpmaddwd`.
   - Celkový zisk kombinace `2-socket NUMA + Q4_0`: **`~2.5×–3.0×`** vyšší `tok/s` oproti současnému `1-socket Q8_0` a poloviční spotřeba RAM pro velké modely!

### Úroveň 3 — Nahrávání velkých modelů (> 2.5 GiB) do RAM nad 4 GiB
ISO + Multiboot 1 nemůže načíst např. `8 GiB` nebo `30 GiB` `.asmbin` pod 3 GiB PCI díru. Nabízejí se dvě čisté cesty:
1. **Varianta A — QEMU NVDIMM / `memory-backend-file` (nejjednodušší pro Proxmox VE):**
   - V QEMU parametrech VM (`qm set ... -args`) se připojí `.asmbin` soubor na hostu jako virtuální NVDIMM mapovaný přímo na pevnou 64bit fyzickou adresu nad 4 GiB (např. `0x400000000` = `16 GiB`, `readonly=on` nebo `share=off`).
   - **Výhoda:** nulové diskové drivery v assembleru, boot i 30 GB modelu trvá stále **~200 ms**, zero-copy přístup přímo z RAM!
2. **Varianta B — Polling `VirtIO-blk` nebo `AHCI` driver v `02-baremetal-os`:**
   - ~250–400 řádků assembleru, načte `.asmbin` ze surového VirtIO disku / NVMe / SATA (přes `local-lvm` nebo `jedna`, kde je `340 GiB` volných) rovnou do 64bit RAM nad 4 GiB rychlostí DMA (`2–5 GB/s` z page-cache hosta).
   - **Výhoda:** funguje nejen na Proxmoxu, ale i na čistém železe (bare-metal serveru).
- Současně doplnit do `.asmbin` hlavičky `HDR_OFF_LM_HEAD` (pro `tie_word_embeddings=False`), zvednout `Q8_MAX_K` na `32768` a přidat podporu sharded `.safetensors` do `export_weights.py`.

### Úroveň 4 — MoE (`Qwen3-30B-A3B`) — nejlepší volba pro tento server
Na serveru se **156 GiB volné RAM** a **pomalou DDR3-800 pamětí** je architektura **Mixture-of-Experts (`Qwen3-30B-A3B`)** naprosto ideální:
- Celý model má `~30B` parametrů (`~31.5 GB` v Q8_0 nebo **`~16.7 GB` v Q4_0**) — do RAM se vejde s obrovskou rezervou.
- Na každý generovaný token ale router vybere jen **8 ze 128 expertů**, takže CPU čte z RAM pouze **~3.0B aktivních parametrů**!
- Získáš kvalitu 30B třídy při rychlosti odpovídající 3B hustému modelu (~`6–7.5 tok/s` v Q4_0 + 2-socket NUMA).
- Implementace: v `transformer.asm` přidat lineární router matmul (`dim → 128`), `softmax` + `top-8` výběr, a 8× spuštění menšího expert MLP (`2048 ↔ 768`).

---

## 5. Odhad výkonu (`tok/s`) a nároků na RAM na `10.0.1.63`

Kalibrováno přímo z našeho změřeného benchmarku na VM `250` (`Qwen3-0.6B`, `11.92–12.33 tok/s` při `6` jádrech, efektivní 1-socket propustnost `~7.55 GB/s`, 2-socket NUMA odhad `~12–13.5 GB/s`, `Q4_0` `1.89×` méně bajtů s lehkou režií dekvantizace v AVX1).

| Model | Aktivní / celkem parametrů | Velikost modelu (`Q8_0 v2` / `Q4_0`) | Doporučená RAM VM (`ctx=8192`) | Decode `1-socket Q8_0` *(současný engine)* | Decode `2-socket NUMA Q8_0` *(odhad)* | Decode `2-socket NUMA Q4_0` *(odhad)* |
|---|---|---|---|---:|---:|---:|
| **`Qwen3-0.6B`** *(nyní běží)* | `0.6B / 0.6B` | `614 MiB` / `~330 MiB` | `2–3 GiB` | **`11.9–12.3 tok/s`** *(změřeno)* | `~17–19 tok/s` | `~26–30 tok/s` |
| **`Qwen3-1.7B`** | `1.7B / 1.7B` | `~1.71 GiB` / `~0.90 GiB` | `4 GiB` *(vejde se i do 3 GiB s ctx=2048)* | `~4.0–4.3 tok/s` | `~6.5–7.5 tok/s` | **`~11–13 tok/s`** |
| **`Qwen3-4B`** | `4.0B / 4.0B` | `~3.98 GiB` / `~2.11 GiB` | `8 GiB` | `~1.7–1.8 tok/s` | `~2.8–3.2 tok/s` | **`~5.0–5.8 tok/s`** |
| **`Qwen3-8B`** | `8.2B / 8.2B` | `~8.10 GiB` / `~4.29 GiB` | `12–16 GiB` | `~0.85 tok/s` | `~1.4–1.6 tok/s` | **`~2.5–3.0 tok/s`** |
| **`Qwen3-14B`** | `14.8B / 14.8B` | `~14.6 GiB` / `~7.74 GiB` | `24 GiB` | `~0.48 tok/s` | `~0.8–0.9 tok/s` | **`~1.4–1.7 tok/s`** |
| **`Qwen3-30B-A3B` (MoE)** | **`~3.0B` / `~30B`** | `~31.5 GB` / **`~16.7 GB`** | `24–40 GiB` | `~2.3–2.5 tok/s` | `~3.8–4.4 tok/s` | **`~6.0–7.5 tok/s`** |

*(Pozn.: Prefill na `llm.asm` používá stejné GEMV jádro token po tokenu, takže prefill rychlost je podobná decode rychlosti; zavedením dávkovaného `GEMM` pro prefill by se zpracování dlouhých promptů zrychlilo řádově `3×–6×`.)*

---

## 6. Doporučený postup, pokud půjdeme dál
1. **Pro rychlé chatování s větší inteligencí:** `Úroveň 1 + 2` + **`Qwen3-1.7B Q4_0`** nebo **`Qwen3-4B Q4_0`** (`~5–13 tok/s`, kontext `ctx=16384` s FP16 KV-cache).
2. **Pro maximální inteligenci na tomto serveru:** `Úroveň 1–4` + **`Qwen3-30B-A3B Q4_0`** přes QEMU NVDIMM mapping (`~24–32 GiB` z `156 GiB` volných, **`~6–7.5 tok/s`**, `ctx=16384–32768`).
