# Handoff — AIOS Trio v2 (`scratch/`, `/trio`, 16 KiB Serial, Superman Script Fix)

**Baseline commit:** `2c4543e` (on branch `master`; updated 2026-11-30)  
**Completed so far:** **Wave 1.1** (`e9686aa`) + **Wave 1.2** (`37c430a`) + **Wave 1.3** (`283392f`) + **Wave 2.1** (`4c3d90f`) + **Wave 2.2** (`61c1ecd`) + **Wave 2.3** (`fa41640`, `2c4543e`; root `.md` docs updated afterwards)  
**Remaining:** only the optional **Wave 3** (batched `GEMM` prefill, section 4). *(Do **not** implement Wave 3 unless requested.)* `VM 255` was provisioned and live-verified on 2026-12-01; see `docs/handoff_superman.md`.

---

## 1. Current Verified Baseline (Do Not Re-Discover)

### 1.1 Proxmox Host `10.0.1.63` (`sarkastic`)
- **Hardware:** Proxmox VE 8.4.0, QEMU 9.2.0, `2× Intel Xeon E5-2420 v2 @ 2.20 GHz` (`12` physical cores / `24` threads, **AVX1 + SSSE3 + SSE4.1/4.2 + F16C**, **NO AVX2 / NO FMA**), `188 GiB` DDR3-800 RAM (`88 GiB` available while Trio + `105`/`106` run).
- **Storage:**
  - `pve/aios-models` (`109 GiB` ext4 at `/mnt/aios-models`, `75 GiB` used / `29 GiB` free).
  - `jedna` thin pool (`~332 GiB` free at the time of writing; since then thin LV `jedna/vm-superman-235b` `160G` was created for `VM 255`, pool 73.99 % after the export, see `docs/handoff_superman.md`).
  - `pve-root` (`/`) has only **`14 GiB` free** — **NEVER** download shards to `/tmp`; always pass `--tmp-dir` on a model LV and remove `.tmp` + temporary build containers (`CT 251 --purge`) afterwards.
- **Running VMs (currently live):**
  - `VM 105` (`TrueNAS`) and `VM 106` (`AlPaka`) — **DO NOT TOUCH**.
  - `VM 250` (`asm-llm-os`, stopped): `Qwen3-0.6B` `Q8_0` (`3 GiB` RAM, `634 MiB` ISO).
  - `VM 252` (`asm-llm-30b-instruct`, running; restarted 2026-11-30 on the 16 KiB ISO, model memory 50/50 across NUMA nodes, idle CPU `3.6–3.8%`): `Qwen/Qwen3-30B-A3B-Instruct-2507` (`16.34 GiB` `Q4_0` `.asmbin` v3, `8 GiB` RAM, `12` cores `2×6` NUMA 50/50, `ctx=40960`, `asm-llm-30b-os.iso`, boot `1429 ms`, `/bench` `6.46 / 5.46 tok/s`, idle CPU `4.0%`).
  - `VM 253` (`asm-llm-30b-coder`, running): `Qwen/Qwen3-Coder-30B-A3B-Instruct` (`16.34 GiB` `Q4_0` `.asmbin` v3, `8 GiB` RAM, `12` cores `2×6` NUMA 50/50, `ctx=40960`, `asm-llm-30b-os.iso`, boot `2084 ms`, `/bench` `5.77 / 5.46 tok/s`, idle CPU `4.0%`).
  - `VM 254` (`asm-llm-next-80b`, running): `Qwen/Qwen3-Next-80B-A3B-Instruct` (`42.22 GiB` `Q4_0` `.asmbin` v4 Gated DeltaNet + Gated Attention + 512-expert MoE + Shared Expert, `8 GiB` RAM `maxmem=64G`, `12` cores `2×6` NUMA 50/50, `ctx=40960`, `asm-llm-next-80b-os.iso`, boot `616 ms`, `/bench` `4.22 / 4.05 tok/s`, Czech chat `4.71 / 4.13 tok/s`, idle CPU `3.0%`).
  - `VM 255` (`asm-llm-235b-superman`): was not provisioned when this was written (`missing` in `/mode status`); since 2026-12-01 it exists (stopped while Trio runs), `16384` MiB RAM, NVDIMM `addr=0x480000000`.
- **Build note for host:** `python3-numpy`, `python3-requests`, `nasm`, `xorriso`, `grub-*` are **not** installed directly on Proxmox host (`10.0.1.63`). When building ISOs or running `test_math.py` / `verify_*_ref.py`, provision temporary Debian 12 `CT 251` from cached `local:vztmpl/debian-12-standard_12.12-1_amd64.tar.zst` (`--unprivileged 0`, `--mp0 /mnt/aios-models,mp=/mnt/aios-models`) and `pct destroy 251 --purge` when done.

### 1.2 Local Repo State
- **Tests:** `cli\.venv\Scripts\python.exe -m pytest cli/tests` -> **`80 passed`** (`test_cli.py`, `test_tools.py`, `test_trio_v2.py`, `test_workflow.py`).
- **Untracked files in repo root:** `haiku.txt` and `pokus.txt` — **DO NOT** delete or commit them.
- **Key files:**
  - `cli/aios_cli/`: `vm_registry.py`, `transport.py`, `scratch.py`, `tools.py`, `workflow.py`, `app.py`, `__main__.py`, `markdown_view.py`.
  - `llm.asm/02-baremetal-os/`: `os_constants.inc`, `kernel.asm`, `boot.asm`, `drivers.asm`, `smp.asm`, `linker.ld`.
  - `llm.asm/shared/`: `constants.inc`, `math.asm`, `matmul.asm`, `threads.asm`, `tokenizer.asm`, `transformer.asm`.
  - `scripts/deploy_superman_235b.sh`, `llm.asm/scripts/export_moe_q4.py`, `aios-wt.cmd`, `aios-wt.ps1`, `docs/qwen3_next_v4_spec.md`.
- **Root `.md` files:** `implementation_plan.md`, `jobs_done.md`, `README_CZ.md`, `README.md`, `nice_to_have.md` exist (`PLUGIN_DEV.md` does not exist).

### 1.3 Verified Pitfalls (Already Researched — Do Not Re-Discover)
- **`MAX_PROMPT_TOKENS` vs `LINE_BUF_SIZE`:** `llm.asm/shared/tokenizer.asm:36-38` (`tok_encode_bpe`) maps 1 raw UTF-8 byte -> 1 base `uint32` token ID in-place before BPE merges, clamping raw byte length to `MAX_PROMPT_TOKENS` (`llm.asm/shared/constants.inc:130`, now `20480`; was `8192`). Raising `LINE_BUF_SIZE` to `16384` **required** raising `MAX_PROMPT_TOKENS` to `20480` (or `>= 16448`), otherwise prompts > ~8180 B are silently truncated (done in `4c3d90f`; verified live with a `9490 B` canary).
- **UART per-byte VGA cursor VMEXITs:** `llm.asm/02-baremetal-os/drivers.asm:494-579` (`console_readline`) called `console_putc` -> `vga_update_cursor` (4 CRTC `out` VMEXITs) on every received byte (~65k VMEXITs for 16 KiB). Deferring `vga_update_cursor` until RX FIFO is empty (before `bsp_idle_wait`) and on `\r`/`\n`/BS avoids slowdown while preserving serial echo (implemented in `4c3d90f`, dirty flag `rl_cursor_dirty`).
- **OS `.bss` & memory map:** Raising `LINE_BUF_SIZE` (`1024 -> 16384`) and `MAX_PROMPT_TOKENS` (`8192 -> 20480`) adds `< 70 KiB` total; no stack, Multiboot, or page-table limit is hit (`runtime.asm` computes `min_floor` dynamically from `_kernel_end`).
- **`transport.py` & `app.py` test invariants:**
  - `test_cli.py:516-518` asserts exact substrings `"idle_deadline = time.monotonic() + idle_timeout"` and `"total_deadline = now + max_total_timeout"` in `_build_remote_relay_script(...)`.
  - `test_cli.py:454-474` (`test_bottom_toolbar_right_aligns_cwd_and_truncates`) asserts exact character widths `250`/`150` — keep `left_plain` and `left_html` in `_bottom_toolbar` strictly synchronized when updating `1023` -> `SERIAL_MAX_BYTES` (done in `61c1ecd`).
  - `AiosReplApp.__init__(..., system_prompt=None)` must keep `None` as default so existing unit tests do not get extra `/system` lines in `sent_lines[0]`.
- **`deploy_superman_235b.sh` KV-cache RAM & exporter deps:**
  - `Qwen3-235B-A22B` has `94` layers (`kv_dim=512`), needing `7.34 GiB` for FP16 KV-cache at `ctx=40960`. With `--memory 8192`, QEMU's above-4G contiguous E820 region is only `5 GiB` (`OOM`). Use `--memory 12288` (`6144` MiB per NUMA node -> `9 GiB` contiguous above 4G, safely below NVDIMM `addr=0x400000000` at 16 GiB). *(Applied in `fa41640`; superseded 2026-12-01: VM 255 now runs `16384` MiB with NVDIMM `addr=0x480000000` and `12288` is unverified, see `docs/handoff_superman.md`; `9 GiB` contiguous vs `7.34 GiB` KV cache at `ctx=40960`.)*
  - `export_moe_q4.py` uses `--output` or `--out` (`--out` preferred), `--tmp-dir`, and imports both `numpy` and `requests` (missing on Proxmox host -> use `CT 251` fallback).
- **`ToolExecutor.run_pytest`:** Runs with `cwd=target_dir` and `PYTHONPATH=target_dir` so `from solution import ...` in `test_solution.py` works inside `scratch/<run>/`.

---

## 2. Completed Work (Wave 1.1 – Wave 2.3)

- **DONE — Wave 1.1 (`e9686aa`):** Shared `scratch/` workspace & sandboxed `run_pytest`:
  - `.gitignore` ignores `scratch/`.
  - `cli/aios_cli/scratch.py`: `ScratchManager` (lazy `scratch/`, `YYYYMMDD_HHMMSS_<slug>/` runs, `is_inside_scratch`, `clean`, persistent `notes.md`) and `file_link_markup()` (Rich OSC 8 `file:///` links).
  - `cli/aios_cli/tools.py`: `run_pytest(path=".")` strictly sandboxed inside `scratch/` (`shell=False`, `timeout=15`, `PYTHONPATH` set); `build_tool_primer()` remains single-line `292 B <= 315 B`.
  - `cli/aios_cli/app.py`: scoped auto-approve only for `write_file` inside `scratch/` (always prompts outside `scratch/` and for `powershell`), clickable links on scratch writes, `/scratch [list|path|clean [all]]`, `/notes [show|add <text>|clear]`.
- **DONE — Wave 1.2 (`37c430a`):** Upgraded `ask_vm`, bounded coder peer loop, role prompts, and clean UI:
  - `cli/aios_cli/vm_registry.py`: `SYSTEM_PROMPT_AUTO = "__role__"`, `VmProfile.default_system_prompt` (role-tailored prompts for `252` coordinator, `253` coder, `254` skeptical reviewer), `get_default_system_prompt(vmid)`, `get_vm_short_tag(vmid)`.
  - `cli/aios_cli/__main__.py` & `app.py`: `--system` defaults to `None` -> `SYSTEM_PROMPT_AUTO` (per-VM role prompts synced on start, `/vm`, `/clear`, `query_peer_vm`; `/system default` restores role defaults).
  - `cli/aios_cli/tools.py` & `app.py`: `ask_vm(target, prompt, files=None)` reads files from workspace/`scratch/` and prepends `[file: ...]` capped to `max_peer_prompt_bytes` (was `850` in Wave 1.2; now `PEER_PROMPT_BYTES = SERIAL_MAX_BYTES - 512` = `15871`, Wave 2.2); bounded 3-step `scratch/`-sandboxed peer tool loop (`write_file`, `read_file`, `run_pytest`; excludes `ask_vm`, `ask_coder`, `powershell`) when delegating to `253` (`coder`); directional routing headers (`🤖 252 → 253 (coder)`).
  - `cli/aios_cli/markdown_view.py` & `app.py`: `is_pure_tool_call_text()` suppresses redundant `─── Markdown ───` post-render block on pure `<tool_call>` turns.

---

### 2.1 Wave 1.3 — Deterministic `/trio <task>` Pipeline — DONE (`283392f`)
- `cli/aios_cli/trio.py` (`TrioPipeline`, `TrioRunResult`, `extract_python_files_from_response`, `review_has_critical_issues`), `/trio` in `app.py`, `--trio TASK` in `__main__.py` (exit code `0` only if the final `pytest` passed).
- Steps: `254` writes `spec.md` -> `253` writes `solution.py` + `test_solution.py` (bounded scratch tool loop, fallback extraction from code blocks) -> local `pytest` (`0` tokens, max `2` fix iterations) -> `254` review `review.md` with `VERDICT: CRITICAL|OK` (max `1` fix pass) -> Czech summary with clickable links. Artifacts in `scratch/YYYYMMDD_HHMMSS_<slug>/`.

### 2.2 Wave 2.1 — 16 KiB Serial Input in the OS — DONE (`4c3d90f`)
- `LINE_BUF_SIZE` `1024 -> 16384` (`llm.asm/02-baremetal-os/os_constants.inc:92`), `MAX_PROMPT_TOKENS` `8192 -> 20480` (`llm.asm/shared/constants.inc:130`), `console_readline` defers `vga_update_cursor` until the RX FIFO is empty (`rl_cursor_dirty`).
- Built in temporary `CT 251` (`make AVX1=1 FAST_Q8=1`): ISA audit `0` AVX2 / `0` FMA in `asm-llm-os.elf` and `asm-llm`; `test_math.py`, `verify_moe_ref.py`, `verify_qwen3_next_ref.py` passed. One thin ISO (`20301824 B`, sha256 `f13ff70a…7f1bc2`) deployed as both `asm-llm-30b-os.iso` and `asm-llm-next-80b-os.iso`; old ISOs in `/mnt/aios-models/iso-backup-pre16k/` on the host; `CT 251` destroyed with `--purge` (`pct list` clean).
- The OS system-prompt buffer was `1024 B` (`/system` limited to `1023 B`); fixed in the source in `af500b1` (`SYS_PROMPT_BUF_SIZE = 16384`), and the ISO rebuilt from `49569f1` was deployed to VMs `252`/`253`/`254` on 2026-11-30 (sha256 `a299b6e4…534384`, same cmdline `ctx=40960 max_tokens=2048 think=1`; previous ISOs in `/mnt/aios-models/iso-backup-pre-sysbuf/`). Verified on VM `252`: a `3026 B` system prompt with the code word at its end answered `QUOKKA-3082`.

### 2.3 Wave 2.2 — Chunked Paced Relay, 16 KiB CLI Budgets, Restart & Live Verification — DONE (`61c1ecd`)
- `SERIAL_MAX_BYTES = 16383` (`transport.py`); relay sends `64 B` chunks with `select` echo draining, `256 B` un-echoed window, `10 s` echo-stall timeout -> error; `PEER_PROMPT_BYTES = SERIAL_MAX_BYTES - 512` (`tools.py`), `TRIO_PROMPT_BYTES = SERIAL_MAX_BYTES - 1024` (`trio.py`); toolbar shows `B/16383`. `pytest cli/tests` -> `80 passed`.
- VMs `252`, `253`, `254` restarted sequentially on the new ISO: model memory interleaved 50/50 across NUMA nodes, idle CPU `3.6–3.8%`.
- **Live 8+ KiB canary (VM `252`):** single `9490 B` prompt (code word at start and end, `117` filler sentences) answered `ZEBRA-7741 QUOKKA-3082 117` — no truncation. Prefill `1950 tok` at `5.55 tok/s`, decode `3.98 tok/s`, `359.67 s` total.
- **Live `--trio` (`is_prime(n)`, `--vmid 252`, peers `253`/`254`):** exit `0`, `15 min 40 s`, artifacts `spec.md`, `solution.py`, `test_solution.py`, `review.md` in `scratch/20261130_071904_…/`, final `pytest: 1 passed`; `solution.py` cross-checked against a reference for `n` in `[-50, 5000)`. Observations: (a) `253` did not emit `write_file` tool calls, files came from the code-block fallback; (b) `254`'s review began `VERDICT: CRITICAL` but its own reasoning then found the code correct — a false positive costing one unnecessary fix pass; (c) the coder produced a single test function (follow-ups in `nice_to_have.md`).

### 2.4 Wave 2.3 — `scripts/deploy_superman_235b.sh` Fix & Root Docs — DONE (`fa41640`, `2c4543e`; docs in the following commit)
- Script (LF): `--out`, `${MOUNT_DIR}/.tmp` + `--tmp-dir`, `--scsihw virtio-scsi-pci --scsi0 …,media=cdrom`, `--boot order=scsi0`, `--balloon 0`, `--memory 12288` (`6144` MiB/node, QEMU `-m 12288`), `CT 251` fallback with `EXIT` cleanup trap (template `debian-12-standard_12.12-1`). Verified only by `bash -n` + unit test; **not executed**, `VM 255` still not provisioned.
- All 5 root `.md` files updated.

---

## 3. Remaining Work
- Nothing mandatory. Only the optional Wave 3 below; follow-ups are collected in `nice_to_have.md`.

---

## 4. Optional Wave 3 (Do Not Implement Yet)
- Batched `GEMM` prefill (`B=8..16`) in `llm.asm/shared/matmul.asm` + `llm.asm/shared/transformer.asm` — only after measuring real `/trio` prefill times in Wave 1+2. Measured input: prefill `5.55 tok/s` on VM `252` (`1950` tokens in the 8+ KiB canary) and `15 min 40 s` wall clock for one `/trio` run; decide whether this latency justifies Wave 3. Not started.
