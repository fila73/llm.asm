# Handoff — AIOS Trio v2 (`scratch/`, `/trio`, 16 KiB Serial, Superman Script Fix)

**Baseline commit:** `79baf6d` (on branch `master`)  
**Goal for next session:** Implement **Wave 1** + **Wave 2** cleanly using thin-coordinator + subagent delegation, local git commits per logical milestone, tests, and doc updates (`implementation_plan.md`, `jobs_done.md`, `README_CZ.md`, `README.md`, `nice_to_have.md`).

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
- **Build note for host:** `python3-numpy`, `nasm`, `xorriso`, `grub-*` are **not** installed directly on Proxmox host (`10.0.1.63`). When building ISOs or running `test_math.py` / `verify_*_ref.py`, provision temporary Debian 12 `CT 251` from cached `local:vztmpl/debian-12-standard_12.12-1_amd64.tar.zst` (`--unprivileged 0`, `--mp0 /mnt/aios-models,mp=/mnt/aios-models`) and `pct destroy 251 --purge` when done.

### 1.2 Local Repo State
- **Tests:** `cli\.venv\Scripts\python.exe -m pytest cli/tests` -> **`59 passed`** (`test_cli.py`, `test_tools.py`, `test_workflow.py`).
- **Untracked files in repo root:** `haiku.txt` and `pokus.txt` — **DO NOT** delete or commit them.
- **Key files:**
  - `cli/aios_cli/`: `vm_registry.py`, `transport.py`, `tools.py`, `workflow.py`, `app.py`, `__main__.py`, `markdown_view.py`.
  - `llm.asm/02-baremetal-os/`: `os_constants.inc`, `kernel.asm`, `boot.asm`, `drivers.asm`, `smp.asm`.
  - `llm.asm/shared/`: `constants.inc`, `math.asm`, `matmul.asm`, `threads.asm`, `tokenizer.asm`, `transformer.asm`.
  - `scripts/deploy_superman_235b.sh`, `aios-wt.cmd`, `aios-wt.ps1`, `docs/qwen3_next_v4_spec.md`.

---

## 2. Wave 1 — `aios-cli` Shared `scratch/`, Upgraded Cooperation, Role Prompts, `/trio` & Clean UI

*(Pure Python/CLI work — no VM restarts required.)*

1. **Shared `scratch/` Workspace & Clickable Links (`cli/aios_cli/scratch.py`, `.gitignore`, `tools.py`, `app.py`):**
   - Add `scratch/` to `.gitignore`.
   - Create `<repo>/scratch/` management (`ScratchManager`):
     - Per-task run directory `scratch/YYYYMMDD_HHMMSS_<slug>/` (plus `scratch/notes.md` for persistent cross-`/clear` notes).
     - CLI commands: `/scratch [list|path|clean]` and `/notes [show|add <text>|clear]`.
   - **Scoped Auto-Approve:**
     - `write_file` targeting a path strictly resolved inside `scratch/` (check `.resolve().is_relative_to(scratch_root)`!) runs **without `[y/N/a]` prompt**. Outside `scratch/`, keep `[y/N/a]`.
     - Add safe non-arbitrary tool `run_pytest(path=".")`: runs `sys.executable -m pytest` ONLY on paths strictly inside `scratch/` with timeout (e.g. `15s`) and capped output; NEVER auto-approve arbitrary `powershell`.
   - **Clickable Terminal Links:**
     - Print Rich OSC 8 hyperlinks (`[link=file:///...]` with forward slashes) in terminal output for created/reviewed files in `scratch/`.

2. **Upgraded `ask_vm` & Bounded Peer Tool Loop (`tools.py`, `app.py`):**
   - Extend `ask_vm(target, prompt, files=None)`:
     - When `files` (list of relative paths inside `scratch/` or `cwd`) is provided, CLI automatically reads and prepends their contents (capped safely within serial line limits) to the peer prompt so `252` never forgets to pass the code to `254` (`next`).
   - Bounded peer tool loop when calling `coder` (`253`) via `ask_vm`:
     - Allow `coder` up to `max_peer_tool_steps = 3` within `scratch/` (`write_file`, `read_file`, `run_pytest`), **explicitly excluding `ask_vm` / `ask_coder` / `powershell`** (prevents recursive VM loops!).

3. **Role-Specific System Prompts (`cli/aios_cli/vm_registry.py`, `app.py`):**
   - Replace/augment single `DEFAULT_SYSTEM_PROMPT` with role-tailored defaults per `VmProfile` (still overridable by `--system`, `--no-system`, and `/system`):
     - **VM `252` (`general` / Coordinator):** Reply in the user's language (even after English tool outputs), be concise and non-pushy, when delegating via `ask_vm` always pass `files=[...]` or full code, summarize final result + file paths.
     - **VM `253` (`coder`):** Write clean, defensive code handling edge cases (types like `bool`/`float`, `math.isqrt`, bounds) and write accompanying `pytest` tests in `scratch/` when asked.
     - **VM `254` (`architect` / Reviewer):** Act as a skeptical senior reviewer — explicitly check type errors (`bool` in Python `int` functions), precision/overflow (`int(n**0.5)` vs `math.isqrt`), edge cases, complexity, and missing tests instead of rubber-stamping.

4. **Deterministic `/trio <task>` Pipeline (`cli/aios_cli/trio.py` or `workflow.py` + `app.py`):**
   - Add `/trio <task>` REPL command (and optional `--trio <task>` CLI flag):
     1. Create `scratch/<timestamp>_<slug>/`.
     2. Send task to **VM `254` (`next`)** -> write concise spec & edge cases to `spec.md`.
     3. Send spec + task to **VM `253` (`coder`)** (with bounded `scratch/` tool loop or structured extraction) -> produce `solution.py` & `test_solution.py` inside the run folder.
     4. Run local `pytest` in Python (`0` LLM tokens); if tests fail, send traceback back to **VM `253`** (max `2` fix iterations) and re-run `pytest`.
     5. Send `solution.py` + `test_solution.py` + pytest summary to **VM `254` (`next`)** for critical code review -> write `review.md` (if critical bugs found, optional 1 fix pass on `253` + `pytest`).
     6. Print concise summary in Czech + clickable `file:///` links to `spec.md`, `solution.py`, `test_solution.py`, and `review.md`.

5. **Cleaner Terminal Rendering (`app.py`, `markdown_view.py`):**
   - Suppress the redundant `─── Markdown ───` post-render block when the streamed assistant turn only contains `<tool_call>...</tool_call>` (currently raw `<tool_call>` + `─── Markdown ───` + `🔧 Tool Call` box renders it 3 times).
   - Add clear directional routing headers when invoking peer VMs (`🤖 252 → 253 (coder)`, `🤖 252 → 254 (next)`).

6. **Verification for Wave 1:**
   - Unit tests in `cli/tests/` for `scratch/`, scoped auto-approve, `run_pytest` path sandbox, `ask_vm(..., files=...)`, role prompts, `/trio` pipeline (with `MockTransport`), and suppressed duplicate markdown on pure `<tool_call>`.
   - Live test against running `252` + `253` + `254` via `/trio` on a real task (e.g. `is_prime` or LRU cache) verifying `scratch/` artifacts + passing `pytest`.
   - Commit Wave 1 to local git.

---

## 3. Wave 2 — 16 KiB Serial Input in Bare-Metal OS + `deploy_superman_235b.sh` Fix

1. **16 KiB Serial Line Buffer in Bare-Metal OS (`llm.asm/02-baremetal-os/os_constants.inc`, `kernel.asm`):**
   - Inspect `LINE_BUF_SIZE` in `os_constants.inc` (currently `1024`), `console_readline` in `drivers.asm`/`kernel.asm`, and `.bss` layout (`g_line_buf`).
   - Increase `LINE_BUF_SIZE` to `16384` (16 KiB). Keep `MAX_PROMPT_TOKENS` (`8192`) safe against overflow.
   - Build in temporary `CT 251` (`AVX1=1 FAST_Q8=1`), run `objdump -d` ISA audit (`0` AVX2/FMA), `test_math.py`, `verify_moe_ref.py`, `verify_qwen3_next_ref.py`.
   - Rebuild and deploy thin ISOs:
     - `/var/lib/vz/template/iso/asm-llm-30b-os.iso` (`MODEL=none CMDLINE='ctx=40960 max_tokens=2048' OS_THINK=1`)
     - `/var/lib/vz/template/iso/asm-llm-next-80b-os.iso` (`MODEL=none CMDLINE='ctx=40960 max_tokens=2048' OS_THINK=1`)
     - *(Optionally `/var/lib/vz/template/iso/asm-llm-os.iso` as well if keeping `250` in sync.)*

2. **Chunked Paced Serial Relay in `cli/aios_cli/transport.py`:**
   - Update `prepare_serial_line(..., max_bytes=16383)` (keep default or parameter clean for existing unit tests!).
   - In `_build_remote_relay_script`, send long payloads in small chunks (e.g. `64 B` per chunk, reading/draining echoed bytes between chunks via `select`) instead of `sock.sendall(payload + b"\n")` in one burst, so QEMU's emulated 16-byte 16550 UART FIFO cannot drop characters on 4–16 KiB prompts!
   - Restart VMs `252`, `253`, `254` (`qm stop` then `qm start --timeout 300`), verify `numa_maps` 50/50 split, idle CPU `<5%`, and live-test sending an `~8 KiB` prompt without dropped characters.

3. **Fix `scripts/deploy_superman_235b.sh`:**
   - Fix `--output` -> `--out`.
   - Add `mkdir -p "${MOUNT_DIR}/.tmp"` and `--tmp-dir "${MOUNT_DIR}/.tmp"` (so shards don't fill 14 GiB `pve-root`).
   - Switch VM `255` creation/update from `--ide2` to `--scsihw virtio-scsi-pci --scsi0 "${ISO_STORAGE},media=cdrom"` + `--boot order=scsi0` + `--balloon 0`.
   - Handle missing `python3-numpy` on Proxmox host (`10.0.1.63`): either run export via a temporary Debian 12 CT (`pct` with `--mp0 ${MOUNT_DIR},mp=${MOUNT_DIR}`) or check/install/fail clearly, plus verify `bash -n scripts/deploy_superman_235b.sh` and dry-run arg check against `export_moe_q4.py --help`.

4. **Cleanup & Docs:**
   - Destroy temporary `CT 251 --purge`, verify clean Proxmox host (`qm list`, `pct list`, `free -h`).
   - Run full `cli\.venv\Scripts\python.exe -m pytest cli/tests`.
   - Update all 5 root markdown files (`implementation_plan.md`, `jobs_done.md`, `README_CZ.md`, `README.md`, `nice_to_have.md`) and commit.

---

## 4. Optional Wave 3 (Later Iteration) — Batched `GEMM` Prefill in `llm.asm`

- Only pursue after measuring real `/trio` prefill times in Wave 1+2.
- Batch `B=8..16` prompt tokens across shared projections (`QKV`, `O`, `in_proj_qkvz`, `out_proj`, `router`) in `shared/matmul.asm` + `shared/transformer.asm` using AVX1 micro-kernels, preserving parity in `verify_moe_ref.py` and `verify_qwen3_next_ref.py` (Note: MoE routed experts still vary per token, so realistic net speedup is ~`1.5×–2.5×`).

---

## 5. Starter Prompt for Next Fresh Conversation

Copy-paste this into a new chat:

> Přečti `docs/handoff_trio_v2.md` a implementuj **Vlnu 1** a **Vlnu 2** podle tohoto handoffu (Vlnu 3 zatím nedělej). Drž se režimu tenkého koordinátora a subagentů, ukládej práci po malých logických commitech do lokálního gitu, průběžně testuj (včetně živého testu `/trio` a `8+ KiB` promptu na běžícím Triu `252`/`253`/`254`), ukliď po sobě dočasný `CT 251` a udrž aktuální všechny `.md` soubory.
