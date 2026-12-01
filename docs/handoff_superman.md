# Handoff — Režim Superman (`VM 255`: `Qwen/Qwen3-235B-A22B-Instruct-2507`)

**Target goal:** Export, deploy, and live-verify **VM `255` (`asm-llm-235b-superman`)** on Proxmox host `10.0.1.63`, including full `/mode superman` ↔ `/mode trio` switching against the live Trio (`252`, `253`, `254`).  
**Recommended mode:** Run overnight with `/goal` (~`10–12 hours` streaming download + quantization of `118` BF16 shards).

---

> **Update 2026-11-30:** the script bugs listed in item 3 of section 2 ("`deploy_superman_235b.sh` bugs to fix first": `--out`, `.tmp` + `--tmp-dir`, `virtio-scsi-pci` CD-ROM + `--boot order=scsi0` + `--balloon 0`, `CT 251` fallback) are fixed in `fa41640` / `2c4543e` (verified only by `bash -n` + unit test; the script has NOT been executed, VM 255 is not provisioned). **Reconciled with the script afterwards (see `fix(deploy)` commit):** `LV_SIZE` now defaults to `160G` and `mkfs.ext4 -F -m 1` is used (done); fstab uses `nofail`; the export is idempotent (`${MODEL_BIN}.done` marker, `FORCE_EXPORT=1`); an existing VM 255 is only reconfigured if its name matches and it is stopped (`FORCE_RECONFIGURE=1` overrides the name check). **Still open / inconsistent with this handoff:**
> - The script now uses `--memory 12288` (`6144` MiB per NUMA node, QEMU `-m 12288`) with `MAX_SEQ_LEN=40960`, following `handoff_trio_v2.md` 1.3 (`7.34 GiB` KV cache vs `9 GiB` contiguous above 4G). Section 2 item 2 below recommended `16384` MiB for `ctx=40960`, or `12288` MiB only with `ctx=32768`. The `12288` MiB + `ctx=40960` combination is **not live-verified**; confirm it (or switch to `16384` MiB with `VM_MEMORY_MB=16384`; `VM_MAXMEM` must then still cover model `~126 GiB` + guest RAM) when creating VM 255. RAM is overridable via `VM_MEMORY_MB` (per NUMA node = half, `VM_NODE_MB`).
> - `LV_SIZE` (`160G`) and `mkfs.ext4 -F -m 1` are now **done** in the script (section 2 item 1).
> - Items 4-6 (HTTP retry/backoff in `export_moe_q4.py`, `VmProfile.default_timeout`, 64-bit offset audit) were not touched.
>
> **Update 2026-12-01 (script hardening, still not executed):** `deploy_superman_235b.sh` now takes a phase (`preflight|provision|export|vm|cleanup|all`, default `all`; `export` is meant to run detached via `setsid nohup`, log on the 160G volume). Default `VM_MEMORY_MB=16384` (8192 MiB per NUMA node, replaces the 12288 default above), `VM_MAXMEM=160G`. Preflight checks thin-pool free space (>= 145 GiB), CT storage, root-fs avoidance and host RAM; VM/CT IDs 105/106/250/252/253/254 are protected, only VM 255 and CT 251 are written. The NVDIMM address is no longer fixed at 16 GiB (inside guest RAM for 16384 MiB): `NVDIMM_ADDR` defaults to RAM+2 GiB (`0x480000000` for 16384, `0x380000000` for 12288); the kernel reads it from ACPI NFIT, so no ISO rebuild.

## 1. Verified Target Model Specs (`Qwen/Qwen3-235B-A22B-Instruct-2507`)

Verified directly from HuggingFace `config.json`, `model.safetensors.index.json`, and `tokenizer_config.json`:

| Parameter | Value | Compatibility with `.asmbin` v3 |
|---|---:|---|
| `model_type` | `qwen3_moe` (`Qwen3MoeForCausalLM`) | Supported natively (same as VM `252`/`253`) |
| `hidden_size` | `4096` | `max_K = 8192 <= Q8_MAX_K (16384)` |
| `intermediate_size` / `moe_intermediate_size` | `12288` / `1536` | Supported natively |
| `num_hidden_layers` | `94` | `94` layers |
| `num_attention_heads` / `num_key_value_heads` | `64` / `4` (`head_dim = 128`) | GQA 16:1 supported natively |
| `num_experts` / `num_experts_per_tok` | `128` / `8` (`norm_topk_prob = true`) | Identical to 30B-A3B |
| `tie_word_embeddings` / `vocab_size` | `false` / `151936` | Untied `Q8_0` `lm_head` supported |
| `rope_theta` / `eos_token` / `has_think` | `5000000` / `<|im_end|>` / `False` | Use `think=1` thin ISO (`asm-llm-30b-os.iso`) |
| HF BF16 checkpoint | `118` shards, `36,945` tensors, **`437.9 GiB`** | Streamed 1 shard at a time via `export_moe_q4.py` |
| Exported `.asmbin` v3 (`Q4_0`) | **`~124–126 GiB`** (`~134 GB`), 2 MiB-aligned | Fits `0x400000000 + ~126 GiB < 512 GiB` |
| Expected speed on `10.0.1.63` (DDR3-800) | **`~0.6–0.8 tok/s`** (`22B` active params) | Slow batch/oracle mode; Trio (`252/253/254`) stopped |

---

## 2. Critical Pitfalls Found (Fix Before Starting Export)

1. **`jedna/jedna` LV size & ext4 reserve:**
   - Pool `jedna` has `~332 GiB` free (`pve/aios-models` only has `29 GiB` free — do NOT put `235B` on `pve`!).
   - Done in `scripts/deploy_superman_235b.sh`: `LV_SIZE` default `160G` (was `140G`), formatted with `mkfs.ext4 -F -m 1` (reason: 5% default root reserve on `140G` + `126 GiB` `.asmbin` + two `4 GiB` temp shards risked `ENOSPC`).
2. **Guest RAM & FP16 KV-cache Arena for `94` layers:**
   - `94` layers × `2` × `4` KV heads × `128` × `2 B` = **`188 KiB/token`** (`~7.5 GiB` arena at `ctx=40960`, or `~6.0 GiB` at `ctx=32768`).
   - `8192 MiB` guest RAM only gives `~5 GiB` contiguous above `4 GiB` -> **`40960` would fail arena allocation!**
   - **Script default (unverified):** `VM_MEMORY_MB=12288` (`numa0=6144M, numa1=6144M`, `VM_MAXMEM=160G`) with `ctx=40960`, per `handoff_trio_v2.md` 1.3. **Fallback:** `VM_MEMORY_MB=16384` (`8192M` per node; `maxmem` must still cover model `~126 GiB` + RAM, `160G` is enough, `192G` is also fine) for `ctx=40960` (`~7.5 GiB` arena); `12288` MiB is safe only with `ctx=32768`. Total Superman footprint (`~125 + 16 = 141 GiB`) still leaves `~25–30 GiB` headroom on the `188 GiB` host (`VM 105` + `VM 106` stay running untouched!).
3. **`scripts/deploy_superman_235b.sh` bugs to fix first:**
   - `--output` -> `--out` (matches `export_moe_q4.py`).
   - Add `mkdir -p "${MOUNT_DIR}/.tmp"` and pass `--tmp-dir "${MOUNT_DIR}/.tmp"` (NEVER use `pve-root` `/` which only has `14 GiB` free!).
   - Replace `--ide2` with `--scsihw virtio-scsi-pci --scsi0 "${ISO_STORAGE},media=cdrom"` + `--boot order=scsi0` + `--balloon 0`.
   - Proxmox host `10.0.1.63` does **not** have `python3-numpy` installed -> run `export_moe_q4.py` inside temporary Debian 12 `CT 251` (`--unprivileged 0`, `--mp0 ${MOUNT_DIR},mp=${MOUNT_DIR}`, `python3-numpy`, `curl`, `ca-certificates`), and `pct destroy 251 --purge` afterwards.
4. **HTTP retry/backoff in `llm.asm/scripts/export_moe_q4.py`:**
   - Streaming `118` shards takes ~`10–12 hours`. Port the `curl` + `urllib` 3-retry exponential backoff logic from `export_qwen3_next_q4.py` into `export_moe_q4.py` so a transient HuggingFace blip does not abort shard 97/118!
5. **`aios-cli` & Proxmox timeouts for slow `22B` active inference:**
   - At `~0.6–0.8 tok/s`, a 150-token prefill takes `~200–250 s` with zero serial output before the first decode token.
   - Add `default_timeout: float = 120.0` (`600.0` for `VM 255`) on `VmProfile` in `cli/aios_cli/vm_registry.py`, auto-raise `BareMetalSerialTransport.timeout` (and `max_total_timeout = 3600.0`) when switching to `VM 255`, and pass `--timeout 600` in `ProxmoxController.start_vm` for `VM 255` (preallocating `126 GiB` NVDIMM can exceed `300 s`).
6. **Audit 64-bit ASM offset math for `>128 GiB` `.asmbin` (`llm.asm`):**
   - Check `shared/transformer.asm` & `02-baremetal-os/runtime.asm` / `boot.asm` before export: verify `layer_idx * layer_stride` (`94 * ~1.35 GiB`), `HDR_FILE_SIZE`, `HDR_OFF_LM_HEAD`, and `pdpt_table[4..511]` (`512 GiB` ceiling) use unsigned 64-bit arithmetic with zero 32-bit truncation/sign-extension.

---

## 3. Step-by-Step Execution Plan

1. **Pre-flight fixes & unit tests (local + `llm.asm`):**
   - Audit `llm.asm` 64-bit offset math for `>128 GiB` `.asmbin` (fix if any 32-bit register/imul issue exists, rebuild/re-audit if modified).
   - Add `curl` + retry/backoff to `llm.asm/scripts/export_moe_q4.py` (keep `verify_moe_ref.py` passing).
   - Update `cli/aios_cli/` (`VmProfile.default_timeout = 600.0` for `255`, auto-timeout on `/vm 255` and `/mode superman`, `--timeout 600` in `ProxmoxController.start_vm` for `255`) + unit tests in `cli/tests/`.
   - Fix `scripts/deploy_superman_235b.sh`.
   - Run `pytest cli/tests` and commit fixes to local git.
2. **Host provisioning & overnight export (`10.0.1.63`):**
   - Provision `160G` thin LV `jedna/vm-superman-235b` (`mkfs.ext4 -F -m 1`), mount at `/mnt/aios-superman`, create temporary `CT 251` (`--mp0 /mnt/aios-superman,mp=/mnt/aios-superman`, `cores=8` (= `WORKERS`), `memory=16384`; the script does this itself when host python lacks numpy/requests).
   - Run `python3 -u /root/llm.asm/scripts/export_moe_q4.py --hf-repo Qwen/Qwen3-235B-A22B-Instruct-2507 --out /mnt/aios-superman/qwen3-235b-a22b-q4.asmbin --max-seq-len 40960 --pad-align 2097152 --workers 8 --tmp-dir /mnt/aios-superman/.tmp`.
3. **Create VM `255` & live-verify `/mode superman` ↔ `/mode trio`:**
   - Ensure Trio (`250/252/253/254`) is stopped (`DO NOT touch VM 105 or VM 106!`), create `VM 255` (`12288 MiB` RAM `2×6144 MiB` NUMA by default, or `16384 MiB` `2×8192 MiB` via `VM_MEMORY_MB=16384`, `12` cores, `maxmem=160G`, NVDIMM `nv0` at `0x400000000`, `asm-llm-30b-os.iso`).
   - Test `/mode superman` -> verify boot banner, `12/12` cores, `numa_maps` 50/50 split, `/bench` (`tok/s`), Czech + reasoning prompt with `/system`, idle CPU `<5%`, `free -h`.
   - Test `/mode trio` -> verify `VM 255` stops and `252`, `253`, `254` all restart cleanly and respond!
4. **Cleanup & documentation:**
   - Remove `/mnt/aios-superman/.tmp` and destroy `CT 251 --purge`.
   - Update `implementation_plan.md`, `jobs_done.md`, `README_CZ.md`, `README.md`, `nice_to_have.md`, run `pytest cli/tests`, commit (do NOT touch untracked `haiku.txt` / `pokus.txt`).
