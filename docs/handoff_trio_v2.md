# Handoff — AIOS Trio v2 (`scratch/`, `/trio`, 16 KiB Serial, Superman Script Fix)

**Baseline commit:** `37c430a` (on branch `master`)  
**Completed so far:** **Wave 1.1** (`e9686aa`) + **Wave 1.2** (`37c430a`)  
**Goal for next session:** Finish **Wave 1.3** (`/trio`) + **Wave 2** (16 KiB serial in OS + chunked relay + live `8+ KiB` & `/trio` verification + `deploy_superman_235b.sh` fix + root `.md` docs update) cleanly using thin-coordinator + subagent delegation and local git commits per logical milestone. *(Do **not** implement Wave 3 unless requested.)*

---

## 1. Current Verified Baseline (Do Not Re-Discover)

### 1.1 Proxmox Host `10.0.1.63` (`sarkastic`)
- **Hardware:** Proxmox VE 8.4.0, QEMU 9.2.0, `2× Intel Xeon E5-2420 v2 @ 2.20 GHz` (`12` physical cores / `24` threads, **AVX1 + SSSE3 + SSE4.1/4.2 + F16C**, **NO AVX2 / NO FMA**), `188 GiB` DDR3-800 RAM (`88 GiB` available while Trio + `105`/`106` run).
- **Storage:**
  - `pve/aios-models` (`109 GiB` ext4 at `/mnt/aios-models`, `75 GiB` used / `29 GiB` free).
  - `jedna` thin pool (`~332 GiB` free — reserved for future `VM 255` Superman).
  - `pve-root` (`/`) has only **`14 GiB` free** — **NEVER** download shards to `/tmp`; always pass `--tmp-dir` on a model LV and remove `.tmp` + temporary build containers (`CT 251 --purge`) afterwards.
- **Running VMs (currently live):**
  - `VM 105` (`TrueNAS`) and `VM 106` (`AlPaka`) — **DO NOT TOUCH**.
  - `VM 250` (`asm-llm-os`, stopped): `Qwen3-0.6B` `Q8_0` (`3 GiB` RAM, `634 MiB` ISO).
  - `VM 252` (`asm-llm-30b-instruct`, running): `Qwen/Qwen3-30B-A3B-Instruct-2507` (`16.34 GiB` `Q4_0` `.asmbin` v3, `8 GiB` RAM, `12` cores `2×6` NUMA 50/50, `ctx=40960`, `asm-llm-30b-os.iso`, boot `1429 ms`, `/bench` `6.46 / 5.46 tok/s`, idle CPU `4.0%`).
  - `VM 253` (`asm-llm-30b-coder`, running): `Qwen/Qwen3-Coder-30B-A3B-Instruct` (`16.34 GiB` `Q4_0` `.asmbin` v3, `8 GiB` RAM, `12` cores `2×6` NUMA 50/50, `ctx=40960`, `asm-llm-30b-os.iso`, boot `2084 ms`, `/bench` `5.77 / 5.46 tok/s`, idle CPU `4.0%`).
  - `VM 254` (`asm-llm-next-80b`, running): `Qwen/Qwen3-Next-80B-A3B-Instruct` (`42.22 GiB` `Q4_0` `.asmbin` v4 Gated DeltaNet + Gated Attention + 512-expert MoE + Shared Expert, `8 GiB` RAM `maxmem=64G`, `12` cores `2×6` NUMA 50/50, `ctx=40960`, `asm-llm-next-80b-os.iso`, boot `616 ms`, `/bench` `4.22 / 4.05 tok/s`, Czech chat `4.71 / 4.13 tok/s`, idle CPU `3.0%`).
  - `VM 255` (`asm-llm-235b-superman`): not yet provisioned (`missing` in `/mode status`).
- **Build note for host:** `python3-numpy`, `python3-requests`, `nasm`, `xorriso`, `grub-*` are **not** installed directly on Proxmox host (`10.0.1.63`). When building ISOs or running `test_math.py` / `verify_*_ref.py`, provision temporary Debian 12 `CT 251` from cached `local:vztmpl/debian-12-standard_12.12-1_amd64.tar.zst` (`--unprivileged 0`, `--mp0 /mnt/aios-models,mp=/mnt/aios-models`) and `pct destroy 251 --purge` when done.

### 1.2 Local Repo State
- **Tests:** `cli\.venv\Scripts\python.exe -m pytest cli/tests` -> **`69 passed`** (`test_cli.py`, `test_tools.py`, `test_trio_v2.py`, `test_workflow.py`).
- **Untracked files in repo root:** `haiku.txt` and `pokus.txt` — **DO NOT** delete or commit them.
- **Key files:**
  - `cli/aios_cli/`: `vm_registry.py`, `transport.py`, `scratch.py`, `tools.py`, `workflow.py`, `app.py`, `__main__.py`, `markdown_view.py`.
  - `llm.asm/02-baremetal-os/`: `os_constants.inc`, `kernel.asm`, `boot.asm`, `drivers.asm`, `smp.asm`, `linker.ld`.
  - `llm.asm/shared/`: `constants.inc`, `math.asm`, `matmul.asm`, `threads.asm`, `tokenizer.asm`, `transformer.asm`.
  - `scripts/deploy_superman_235b.sh`, `llm.asm/scripts/export_moe_q4.py`, `aios-wt.cmd`, `aios-wt.ps1`, `docs/qwen3_next_v4_spec.md`.
- **Root `.md` files:** `implementation_plan.md`, `jobs_done.md`, `README_CZ.md`, `README.md`, `nice_to_have.md` exist (`PLUGIN_DEV.md` does not exist).

### 1.3 Verified Pitfalls (Already Researched — Do Not Re-Discover)
- **`MAX_PROMPT_TOKENS` vs `LINE_BUF_SIZE`:** `llm.asm/shared/tokenizer.asm:36-38` (`tok_encode_bpe`) maps 1 raw UTF-8 byte -> 1 base `uint32` token ID in-place before BPE merges, clamping raw byte length to `MAX_PROMPT_TOKENS` (`shared/constants.inc:130`, currently `8192`). Raising `LINE_BUF_SIZE` to `16384` **requires** raising `MAX_PROMPT_TOKENS` to `20480` (or `>= 16448`), otherwise prompts > ~8180 B are silently truncated.
- **UART per-byte VGA cursor VMEXITs:** `llm.asm/02-baremetal-os/drivers.asm:494-579` (`console_readline`) calls `console_putc` -> `vga_update_cursor` (4 CRTC `out` VMEXITs) on every received byte (~65k VMEXITs for 16 KiB). Deferring `vga_update_cursor` until RX FIFO is empty (before `bsp_idle_wait`) and on `\r`/`\n`/BS avoids slowdown while preserving serial echo.
- **OS `.bss` & memory map:** Raising `LINE_BUF_SIZE` (`1024 -> 16384`) and `MAX_PROMPT_TOKENS` (`8192 -> 20480`) adds `< 70 KiB` total; no stack, Multiboot, or page-table limit is hit (`runtime.asm` computes `min_floor` dynamically from `_kernel_end`).
- **`transport.py` & `app.py` test invariants:**
  - `test_cli.py:516-518` asserts exact substrings `"idle_deadline = time.monotonic() + idle_timeout"` and `"total_deadline = now + max_total_timeout"` in `_build_remote_relay_script(...)`.
  - `test_cli.py:454-474` (`test_bottom_toolbar_right_aligns_cwd_and_truncates`) asserts exact character widths `250`/`150` — keep `left_plain` and `left_html` in `_bottom_toolbar` strictly synchronized when updating `1023` -> `SERIAL_MAX_BYTES`.
  - `AiosReplApp.__init__(..., system_prompt=None)` must keep `None` as default so existing unit tests do not get extra `/system` lines in `sent_lines[0]`.
- **`deploy_superman_235b.sh` KV-cache RAM & exporter deps:**
  - `Qwen3-235B-A22B` has `94` layers (`kv_dim=512`), needing `7.34 GiB` for FP16 KV-cache at `ctx=40960`. With `--memory 8192`, QEMU's above-4G contiguous E820 region is only `5 GiB` (`OOM`). Use `--memory 12288` (`6144` MiB per NUMA node -> `9 GiB` contiguous above 4G, safely below NVDIMM `addr=0x400000000` at 16 GiB).
  - `export_moe_q4.py` uses `--output` or `--out` (`--out` preferred), `--tmp-dir`, and imports both `numpy` and `requests` (missing on Proxmox host -> use `CT 251` fallback).
- **`ToolExecutor.run_pytest`:** Runs with `cwd=target_dir` and `PYTHONPATH=target_dir` so `from solution import ...` in `test_solution.py` works inside `scratch/<run>/`.

---

## 2. Completed Work (Wave 1.1 + Wave 1.2)

- **DONE — Wave 1.1 (`e9686aa`):** Shared `scratch/` workspace & sandboxed `run_pytest`:
  - `.gitignore` ignores `scratch/`.
  - `cli/aios_cli/scratch.py`: `ScratchManager` (lazy `scratch/`, `YYYYMMDD_HHMMSS_<slug>/` runs, `is_inside_scratch`, `clean`, persistent `notes.md`) and `file_link_markup()` (Rich OSC 8 `file:///` links).
  - `cli/aios_cli/tools.py`: `run_pytest(path=".")` strictly sandboxed inside `scratch/` (`shell=False`, `timeout=15`, `PYTHONPATH` set); `build_tool_primer()` remains single-line `292 B <= 315 B`.
  - `cli/aios_cli/app.py`: scoped auto-approve only for `write_file` inside `scratch/` (always prompts outside `scratch/` and for `powershell`), clickable links on scratch writes, `/scratch [list|path|clean [all]]`, `/notes [show|add <text>|clear]`.
- **DONE — Wave 1.2 (`37c430a`):** Upgraded `ask_vm`, bounded coder peer loop, role prompts, and clean UI:
  - `cli/aios_cli/vm_registry.py`: `SYSTEM_PROMPT_AUTO = "__role__"`, `VmProfile.default_system_prompt` (role-tailored prompts for `252` coordinator, `253` coder, `254` skeptical reviewer), `get_default_system_prompt(vmid)`, `get_vm_short_tag(vmid)`.
  - `cli/aios_cli/__main__.py` & `app.py`: `--system` defaults to `None` -> `SYSTEM_PROMPT_AUTO` (per-VM role prompts synced on start, `/vm`, `/clear`, `query_peer_vm`; `/system default` restores role defaults).
  - `cli/aios_cli/tools.py` & `app.py`: `ask_vm(target, prompt, files=None)` reads files from workspace/`scratch/` and prepends `[file: ...]` capped to `max_peer_prompt_bytes` (currently `850`, raise in Wave 2.2); bounded 3-step `scratch/`-sandboxed peer tool loop (`write_file`, `read_file`, `run_pytest`; excludes `ask_vm`, `ask_coder`, `powershell`) when delegating to `253` (`coder`); directional routing headers (`🤖 252 → 253 (coder)`).
  - `cli/aios_cli/markdown_view.py` & `app.py`: `is_pure_tool_call_text()` suppresses redundant `─── Markdown ───` post-render block on pure `<tool_call>` turns.

---

## 3. Remaining Work (Execute Next)

### 3.1 Wave 1.3 — Deterministic `/trio <task>` Pipeline (`cli/aios_cli/trio.py`, `app.py`, `__main__.py`)
1. Create `cli/aios_cli/trio.py` (`TrioPipeline`, `TrioRunResult`, `extract_python_files_from_response`, `review_has_critical_issues`):
   - Create `scratch/YYYYMMDD_HHMMSS_<slug>/`, `/clear` + sync role `/system` on `254` and `253`.
   - Step 1 (`254` `next`): write concise `spec.md` + edge cases.
   - Step 2 (`253` `coder` with bounded `scratch/` tool loop): produce `solution.py` & `test_solution.py` in run dir (with fallback extraction from fenced/labeled blocks if model doesn't emit `write_file`).
   - Step 3 (local `pytest` via `tool_executor.run_pytest`, `0` LLM tokens): if failing, send traceback + code back to `253` (max `2` fix iterations) and re-run `pytest`.
   - Step 4 (`254` `next`): critical code review of `solution.py` + `test_solution.py` + pytest summary -> write `review.md` (if critical bugs found, 1 fix pass on `253` + re-run `pytest`).
   - Step 5: Print concise Czech summary + clickable `file_link_markup(...)` links to `spec.md`, `solution.py`, `test_solution.py`, `review.md`.
2. Wire `/trio <task>` in `app.py` (`LOCAL_COMMANDS`, `/help`, `handle_input`, `run_trio`) and `--trio <task>` in `__main__.py`.
3. Add `MockTransport` unit tests in `cli/tests/test_trio_v2.py` (happy path, pytest fail->fix->pass, critical review->fix, `--trio`), run `pytest cli/tests`, commit locally.

### 3.2 Wave 2.1 — 16 KiB Serial Input in Bare-Metal OS + ISO Build/Deploy via `CT 251`
1. Edit `llm.asm/02-baremetal-os/os_constants.inc:92` (`LINE_BUF_SIZE` `1024 -> 16384`), `llm.asm/shared/constants.inc:130` (`MAX_PROMPT_TOKENS` `8192 -> 20480`), and optionally defer per-byte `vga_update_cursor` in `llm.asm/02-baremetal-os/drivers.asm` (`console_readline`).
2. Provision temporary Debian 12 `CT 251` on `10.0.1.63` (`--unprivileged 0 --memory 4096 --cores 4 --mp0 /mnt/aios-models,mp=/mnt/aios-models`), install `nasm binutils gcc make python3 python3-numpy python3-requests xorriso grub-pc-bin grub-efi-amd64-bin grub-common mtools`, sync `llm.asm/`.
3. Build & verify in `CT 251`:
   - `make AVX1=1 FAST_Q8=1 inference test-math os`
   - `objdump -d` ISA audit on `build/asm-llm-os.elf` and `build/asm-llm` (`0` AVX2/FMA instructions).
   - `python3 scripts/test_math.py`, `python3 scripts/verify_moe_ref.py --asm-bin build/asm-llm`, `python3 scripts/verify_qwen3_next_ref.py --asm-bin build/asm-llm`.
   - Build both thin ISOs (`MODEL=none CMDLINE='ctx=40960 max_tokens=2048' OS_THINK=1`) and copy to `/var/lib/vz/template/iso/asm-llm-30b-os.iso` and `/var/lib/vz/template/iso/asm-llm-next-80b-os.iso`.
4. **Destroy `CT 251 --purge`**, verify `pct list` clean, commit OS changes locally.

### 3.3 Wave 2.2 — Chunked Paced Serial Relay, 16 KiB CLI Budget, VM Restart & Live Trio Verification
1. `cli/aios_cli/transport.py`: add `SERIAL_MAX_BYTES = 16383`, default `prepare_serial_line(..., max_bytes=SERIAL_MAX_BYTES)`, send payload in `64 B` chunks with `select` echo draining between chunks in `_build_remote_relay_script` (preserving `idle_deadline = time.monotonic() + idle_timeout` and `total_deadline = now + max_total_timeout`).
2. `cli/aios_cli/app.py`, `tools.py`, `trio.py`: switch hardcoded `1023` / `850` budgets to `SERIAL_MAX_BYTES` (`16383`, keeping `_bottom_toolbar` `left_plain`/`left_html` lengths synced).
3. Add 16 KiB unit tests, run `pytest cli/tests`.
4. Restart Trio VMs `252`, `253`, `254` sequentially (`qm stop` then `qm start --timeout 300`), verify `numa_maps` 50/50 split and idle CPU `<5%`.
5. Run **live `8+ KiB` canary prompt test** (against `252`/`254`) and **live `/trio` test** (e.g. `is_prime(n)` against running `252`/`253`/`254`), verifying `scratch/` artifacts and passing `pytest`. Commit locally.

### 3.4 Wave 2.3 — Fix `scripts/deploy_superman_235b.sh` & Update Root Docs
1. Fix `scripts/deploy_superman_235b.sh` (strictly LF): `--output` -> `--out`, `mkdir -p "${MOUNT_DIR}/.tmp"` + `--tmp-dir`, switch `--ide2` -> `--scsihw virtio-scsi-pci --scsi0 "${ISO_STORAGE},media=cdrom"` + `--boot order=scsi0` + `--balloon 0`, raise `--memory 12288` (`6144` MiB/node), add `CT 251` fallback with `EXIT` cleanup trap if `python3-numpy`/`requests` missing on host. Validate `bash -n` and `export_moe_q4.py --help`, update `test_deploy_superman_script_present_and_lf` in `cli/tests/test_cli.py`, commit.
2. Update all 5 root `.md` files (`implementation_plan.md`, `jobs_done.md`, `README_CZ.md`, `README.md`, `nice_to_have.md`), run final `pytest cli/tests`, check `pct list` / `qm list` / `git status` (`haiku.txt`, `pokus.txt` untouched, `scratch/` ignored), commit.

---

## 4. Optional Wave 3 (Do Not Implement Yet)
- Batched `GEMM` prefill (`B=8..16`) in `shared/matmul.asm` + `shared/transformer.asm` — only after measuring real `/trio` prefill times in Wave 1+2.

---

## 5. Starter Prompt for Next Fresh Conversation

> Přečti `docs/handoff_trio_v2.md`. Wave 1.1 (`e9686aa`) a Wave 1.2 (`37c430a`) jsou hotové. Dokonči zbývající **Wave 1.3** (`/trio`) a celou **Vlnu 2** podle tohoto handoffu (Vlnu 3 zatím nedělej). Drž se režimu tenkého koordinátora a subagentů, ukládej práci po malých logických commitech do lokálního gitu, průběžně testuj (včetně živého testu `/trio` a `8+ KiB` promptu na běžícím Triu `252`/`253`/`254`), ukliď po sobě dočasný `CT 251` a udrž aktuální všechny `.md` soubory.
