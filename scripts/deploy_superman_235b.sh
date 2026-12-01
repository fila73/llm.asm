#!/usr/bin/env bash
# Provision storage, export Qwen3-235B-A22B-Instruct-2507 (.asmbin v3), and create Proxmox VM 255 (never started here).
#
# Usage: deploy_superman_235b.sh [phase]        (or PHASE=<phase>; default: all)
#   preflight  read-only checks (thin pool space, CT storage, RAM); creates nothing
#   provision  thin LV + mkfs.ext4 + mount + fstab
#   export     temporary CT 251 (unless host python has numpy) + long export; writes <model>.done on success
#   vm         create/configure VM 255 (does NOT start it)
#   cleanup    remove MOUNT_DIR/.tmp, destroy CT 251 (--purge), fstrim MOUNT_DIR
#   all        preflight + provision + export + vm (CT 251 is destroyed by the export phase itself); cleanup stays separate
#
# Detached export (survives ssh disconnect; run provision first so the log lands on the big volume):
#   setsid nohup bash scripts/deploy_superman_235b.sh export > /mnt/aios-superman/superman-export.log 2>&1 < /dev/null &
#   tail -f /mnt/aios-superman/superman-export.log ; ls -l /mnt/aios-superman/ (model grows to ~126 GiB)
#   done when the log ends with "Marker ... written" and /mnt/aios-superman/qwen3-235b-a22b-q4.asmbin.done exists.
#
# Writes ONLY to VM ${VMID} (255) and CT ${EXPORT_CT} (251). Other VMs are only read (qm list / qm config).
# VM 105/106 and the Trio VMs 250/252/253/254 are never stopped, started or modified; VMID/EXPORT_CT are refused if
# they equal one of PROTECTED_IDS.
set -euo pipefail

PHASE="${1:-${PHASE:-all}}"

VG_NAME="${VG_NAME:-jedna}"
THIN_POOL="${THIN_POOL:-jedna/jedna}"
LV_NAME="${LV_NAME:-vm-superman-235b}"
LV_SIZE="${LV_SIZE:-160G}"
MOUNT_DIR="${MOUNT_DIR:-/mnt/aios-superman}"
MODEL_BIN="${MODEL_BIN:-${MOUNT_DIR}/qwen3-235b-a22b-q4.asmbin}"

HF_REPO="${HF_REPO:-Qwen/Qwen3-235B-A22B-Instruct-2507}"
WORKERS="${WORKERS:-8}"
PAD_ALIGN="${PAD_ALIGN:-2097152}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-40960}"

VMID="${VMID:-255}"
VM_NAME="${VM_NAME:-asm-llm-235b-superman}"
ISO_STORAGE="${ISO_STORAGE:-local:iso/asm-llm-30b-os.iso}"
# Guest RAM (MiB), split evenly over the 2 NUMA nodes (16384 -> 8192 per node). 12288 is the unverified smaller option.
VM_MEMORY_MB="${VM_MEMORY_MB:-16384}"
VM_NODE_MB="${VM_NODE_MB:-$((VM_MEMORY_MB / 2))}"
# maxmem must cover guest RAM + model (QEMU device memory = maxmem - RAM): 160G - 16G = 144G >= ~126 GiB model.
VM_MAXMEM="${VM_MAXMEM:-160G}"
VM_NVDIMM_SLOTS="${VM_NVDIMM_SLOTS:-2}"
FORCE_EXPORT="${FORCE_EXPORT:-0}"
FORCE_RECONFIGURE="${FORCE_RECONFIGURE:-0}"

EXPORT_CT="${EXPORT_CT:-251}"
CT_TEMPLATE="${CT_TEMPLATE:-local:vztmpl/debian-12-standard_12.12-1_amd64.tar.zst}"
CT_STORAGE="${CT_STORAGE:-local-lvm}"
CT_ROOTFS_GB="${CT_ROOTFS_GB:-8}"

# IDs this script must never write to, whatever VMID/EXPORT_CT say.
PROTECTED_IDS="${PROTECTED_IDS:-105 106 250 252 253 254}"
# Trio VMs: counted as reclaimable by the RAM check (they are stopped only when VM 255 is started, never here).
TRIO_IDS="${TRIO_IDS:-250 252 253 254}"

# Preflight thresholds / overrides (each check can be disabled with its SKIP_* variable set to 1).
POOL_MIN_FREE_GIB="${POOL_MIN_FREE_GIB:-145}"
MODEL_EST_GIB="${MODEL_EST_GIB:-126}"          # used until the real file size is known
MIN_MODEL_GIB="${MIN_MODEL_GIB:-100}"          # sanity floor for the finished export
MEM_OVERHEAD_MB="${MEM_OVERHEAD_MB:-2048}"     # QEMU / kernel overhead on top of model + guest RAM
SKIP_POOL_CHECK="${SKIP_POOL_CHECK:-0}"
SKIP_CT_STORAGE_CHECK="${SKIP_CT_STORAGE_CHECK:-0}"
SKIP_MEM_CHECK="${SKIP_MEM_CHECK:-0}"
ALLOW_DIR_CT_STORAGE="${ALLOW_DIR_CT_STORAGE:-0}"
SKIP_NVDIMM_CHECK="${SKIP_NVDIMM_CHECK:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_EXPORT="${SCRIPT_DIR}/../llm.asm/scripts/export_moe_q4.py"
if [[ -f "${DEFAULT_EXPORT}" ]]; then
    EXPORT_SCRIPT="${EXPORT_SCRIPT:-${DEFAULT_EXPORT}}"
else
    EXPORT_SCRIPT="${EXPORT_SCRIPT:-/root/AIOS/llm.asm/scripts/export_moe_q4.py}"
fi

LV_DEV="/dev/${VG_NAME}/${LV_NAME}"
MODEL_DONE="${MODEL_BIN}.done"
GIB=$((1024 * 1024 * 1024))

die() { echo "ERROR: $*" >&2; exit 1; }
warn() { echo "WARNING: $*" >&2; }

in_list() { # in_list <word> <space separated list>
    local w
    for w in $2; do [[ "$w" == "$1" ]] && return 0; done
    return 1
}

size_to_mib() { # 160G / 16384M / 16384 (MiB) -> MiB
    case "$1" in
        *[Gg]) echo $(( ${1%[Gg]} * 1024 )) ;;
        *[Mm]) echo "${1%[Mm]}" ;;
        *) echo "$1" ;;
    esac
}

if in_list "${VMID}" "${PROTECTED_IDS}"; then die "VMID ${VMID} is protected (${PROTECTED_IDS}); refusing."; fi
if in_list "${EXPORT_CT}" "${PROTECTED_IDS}"; then die "EXPORT_CT ${EXPORT_CT} is protected (${PROTECTED_IDS}); refusing."; fi
[[ "${VMID}" != "${EXPORT_CT}" ]] || die "VMID and EXPORT_CT must differ."

# Refuse to touch an unrelated or running VM. Read-only (qm status / qm config).
check_existing_vm() {
    local current_name
    if ! qm status "${VMID}" >/dev/null 2>&1; then
        return 0
    fi
    current_name="$(qm config "${VMID}" | awk '/^name:/ {print $2}')"
    if [[ "${current_name}" != "${VM_NAME}" && "${FORCE_RECONFIGURE}" != "1" ]]; then
        die "VM ${VMID} exists with name '${current_name}', expected '${VM_NAME}'. Refusing to reconfigure (FORCE_RECONFIGURE=1 to override)."
    fi
    if qm status "${VMID}" | grep -q 'status: running'; then
        die "VM ${VMID} is running; stop it before reconfiguring."
    fi
}

# ---- preflight checks ---------------------------------------------------------------------------------------

# (a) thin pool free data space (lvs data_percent x size) and metadata usage.
check_pool_space() {
    if [[ "${SKIP_POOL_CHECK}" == "1" ]]; then echo "  [skip] thin pool check (SKIP_POOL_CHECK=1)"; return 0; fi
    local line size_b dpct mpct free_gib
    line="$(lvs --noheadings --nosuffix --units b -o lv_size,data_percent,metadata_percent "${THIN_POOL}" 2>/dev/null | head -n1)" || true
    [[ -n "${line}" ]] || die "cannot read thin pool ${THIN_POOL} (lvs failed or empty; SKIP_POOL_CHECK=1 to bypass)."
    read -r size_b dpct mpct <<<"${line}"
    free_gib="$(awk -v s="${size_b}" -v p="${dpct:-0}" 'BEGIN{printf "%d", s*(100-p)/100/1073741824}')"
    echo "  Thin pool ${THIN_POOL}: ${dpct}% data used, ~${free_gib} GiB free, metadata ${mpct}% (need >= ${POOL_MIN_FREE_GIB} GiB free)."
    if awk -v m="${mpct:-0}" 'BEGIN{exit !(m>80)}'; then
        warn "thin pool metadata is ${mpct}% (> 80%); consider extending it before writing ~126 GiB."
    fi
    if (( free_gib < POOL_MIN_FREE_GIB )); then
        die "thin pool ${THIN_POOL} has only ~${free_gib} GiB free, need >= ${POOL_MIN_FREE_GIB} GiB (SKIP_POOL_CHECK=1 or POOL_MIN_FREE_GIB=<n> to override). The pool may be overcommitted by other thin LVs."
    fi
}

# (b) CT rootfs storage has room and is not a directory storage on the host root fs.
check_ct_storage() {
    if [[ "${SKIP_CT_STORAGE_CHECK}" == "1" ]]; then echo "  [skip] CT storage check (SKIP_CT_STORAGE_CHECK=1)"; return 0; fi
    local line stype avail_kib need_gib
    line="$(pvesm status --storage "${CT_STORAGE}" 2>/dev/null | awk 'NR==2')" || true
    [[ -n "${line}" ]] || die "CT_STORAGE '${CT_STORAGE}' not found in pvesm status."
    stype="$(awk '{print $2}' <<<"${line}")"
    avail_kib="$(awk '{print $6}' <<<"${line}")"
    need_gib=$(( CT_ROOTFS_GB + 4 ))
    echo "  CT storage ${CT_STORAGE}: type ${stype}, $(( avail_kib / 1024 / 1024 )) GiB available (need >= ${need_gib} GiB for a ${CT_ROOTFS_GB} GiB rootfs)."
    if [[ "${stype}" == "dir" && "${ALLOW_DIR_CT_STORAGE}" != "1" ]]; then
        die "CT_STORAGE '${CT_STORAGE}' is a directory storage (likely on the small root fs /). Use a thin/LVM storage or ALLOW_DIR_CT_STORAGE=1."
    fi
    if (( avail_kib / 1024 / 1024 < need_gib )); then
        die "CT storage ${CT_STORAGE} has too little free space (< ${need_gib} GiB)."
    fi
}

# MOUNT_DIR must be its own filesystem, never the root fs.
check_mount_not_root() {
    mountpoint -q "${MOUNT_DIR}" || die "${MOUNT_DIR} is not a mountpoint (run the provision phase first)."
    if [[ "$(stat -c %d "${MOUNT_DIR}")" == "$(stat -c %d /)" ]]; then
        die "${MOUNT_DIR} is on the root filesystem; refusing to write the model or temp shards there."
    fi
}

# (c) host RAM: model + guest RAM + configured memory of other running VMs (excluding Trio and VMID).
check_host_memory() {
    if [[ "${SKIP_MEM_CHECK}" == "1" ]]; then echo "  [skip] RAM check (SKIP_MEM_CHECK=1)"; return 0; fi
    local total_mib avail_mib model_mib guest_mib others_mib=0 trio_mib=0 id mem need_mib now_mib rss state
    local other_list="" trio_list=""
    total_mib=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1024 ))
    avail_mib=$(( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) / 1024 ))
    if [[ -f "${MODEL_BIN}" ]]; then
        model_mib=$(( $(stat -c '%s' "${MODEL_BIN}") / 1048576 ))
    else
        model_mib=$(( MODEL_EST_GIB * 1024 ))
    fi
    guest_mib="${VM_MEMORY_MB}"
    while read -r id state; do
        [[ "${state}" == "running" ]] || continue
        [[ "${id}" == "${VMID}" ]] && continue
        mem="$(qm config "${id}" 2>/dev/null | awk -F': ' '/^memory:/ {print $2}' | grep -oE '[0-9]+' | head -n1 || true)"
        mem="${mem:-0}"
        if in_list "${id}" "${TRIO_IDS}"; then
            # Trio VMs pin their model as anonymous memory (share=off,prealloc=on), so what stopping them really
            # frees is the QEMU process RSS, not just the configured guest RAM.
            rss=0
            if [[ -r "/var/run/qemu-server/${id}.pid" ]]; then
                rss="$(awk '/^VmRSS:/ {print int($2/1024)}' "/proc/$(cat "/var/run/qemu-server/${id}.pid")/status" 2>/dev/null || true)"
            fi
            (( ${rss:-0} > mem )) && mem="${rss}"
            trio_mib=$(( trio_mib + mem )); trio_list+=" ${id}=${mem}"
        else
            others_mib=$(( others_mib + mem )); other_list+=" ${id}=${mem}"
        fi
    done < <(qm list | awk 'NR>1 {print $1, $3}')
    need_mib=$(( model_mib + guest_mib + others_mib + MEM_OVERHEAD_MB ))
    echo "  Host RAM: MemTotal ${total_mib} MiB, MemAvailable ${avail_mib} MiB."
    echo "  Need: model ${model_mib} + guest ${guest_mib} + other running VMs ${others_mib} (${other_list:- none}) + overhead ${MEM_OVERHEAD_MB} = ${need_mib} MiB."
    echo "  Trio VMs running (stopped only when VM ${VMID} starts), RSS or configured: ${trio_mib} MiB (${trio_list:- none})."
    if (( need_mib > total_mib )); then
        warn "worst case ${need_mib} MiB exceeds MemTotal ${total_mib} MiB (other VMs at their configured maximum)."
    fi
    # MemAvailable already accounts for what the other VMs use right now, so the abort test compares only
    # model + guest + overhead against MemAvailable + memory freed by stopping the Trio.
    now_mib=$(( model_mib + guest_mib + MEM_OVERHEAD_MB ))
    echo "  Right now: need ${now_mib} MiB, MemAvailable ${avail_mib} + Trio ${trio_mib} = $(( avail_mib + trio_mib )) MiB."
    if (( now_mib > avail_mib + trio_mib )); then
        die "MemAvailable (${avail_mib}) + Trio memory (${trio_mib}) = $(( avail_mib + trio_mib )) MiB cannot cover ${now_mib} MiB (SKIP_MEM_CHECK=1 to override)."
    fi
}

# ---- NVDIMM address ----------------------------------------------------------------------------------------
# QEMU places device memory at ROUND_UP(4 GiB + (RAM - lowmem), 1 GiB), lowmem = 2 or 3 GiB depending on machine
# version. RAM end is therefore between RAM+1 and RAM+2 GiB; a pinned addr must be >= the device memory base, so
# the safe default is the upper bound RAM+2 GiB (1 GiB aligned). 16384 MiB -> 0x480000000, 12288 MiB -> 0x380000000.
# (The old fixed 16 GiB address lies INSIDE guest RAM for 16384 MiB.) The guest kernel reads the address from
# the ACPI NFIT, so any valid address works without an ISO rebuild.
compute_nvdimm_addr() {
    local ram_gib=$(( (VM_MEMORY_MB + 1023) / 1024 ))
    MIN_NVDIMM_ADDR=$(( (ram_gib + 2) * GIB ))
    NVDIMM_ADDR="${NVDIMM_ADDR:-$(printf '0x%x' "${MIN_NVDIMM_ADDR}")}"
}

check_nvdimm_addr() { # needs FILE_SIZE
    if [[ "${SKIP_NVDIMM_CHECK}" == "1" ]]; then echo "  [skip] NVDIMM address check"; return 0; fi
    local addr=$(( NVDIMM_ADDR )) ram_mib="${VM_MEMORY_MB}" maxmem_mib region_lo
    maxmem_mib="$(size_to_mib "${VM_MAXMEM}")"
    (( addr % 2097152 == 0 )) || die "NVDIMM_ADDR ${NVDIMM_ADDR} is not 2 MiB aligned."
    (( addr >= MIN_NVDIMM_ADDR )) || die "NVDIMM_ADDR ${NVDIMM_ADDR} is below the end of guest RAM for ${VM_MEMORY_MB} MiB (need >= $(printf '0x%x' "${MIN_NVDIMM_ADDR}")); QEMU would refuse it."
    (( addr + FILE_SIZE < 512 * GIB )) || die "NVDIMM_ADDR + model size reaches 512 GiB (kernel identity map limit)."
    (( maxmem_mib > ram_mib )) || die "VM_MAXMEM ${VM_MAXMEM} must be larger than guest RAM ${ram_mib} MiB."
    (( (maxmem_mib - ram_mib) * 1048576 >= FILE_SIZE )) || die "VM_MAXMEM ${VM_MAXMEM} - RAM ${ram_mib} MiB is smaller than the model (${FILE_SIZE} bytes)."
    # Lower bound of the end of the device memory region (lowmem = 3 GiB case): (RAM + 1 GiB) + (maxmem - RAM).
    region_lo=$(( ram_mib * 1048576 + GIB + (maxmem_mib - ram_mib) * 1048576 ))
    (( addr + FILE_SIZE <= region_lo )) || die "NVDIMM does not fit into the QEMU device memory region (raise VM_MAXMEM)."
    echo "  NVDIMM addr ${NVDIMM_ADDR} (min $(printf '0x%x' "${MIN_NVDIMM_ADDR}")), end $(printf '0x%x' $(( addr + FILE_SIZE )))."
}

# ---- phases ------------------------------------------------------------------------------------------------

phase_preflight() {
    echo "[preflight] read-only checks"
    if ! lvs "${VG_NAME}/${LV_NAME}" >/dev/null 2>&1; then
        check_pool_space
    else
        echo "  LV ${VG_NAME}/${LV_NAME} exists; thin pool check skipped."
    fi
    check_ct_storage
    check_host_memory
}

phase_provision() {
    echo "[provision] ${LV_SIZE} thin LV ${VG_NAME}/${LV_NAME} on pool ${THIN_POOL}..."
    if ! lvs "${VG_NAME}/${LV_NAME}" >/dev/null 2>&1; then
        check_pool_space
        lvcreate -V "${LV_SIZE}" -T "${THIN_POOL}" -n "${LV_NAME}"
        mkfs.ext4 -F -m 1 "${LV_DEV}"
    else
        echo "  LV ${VG_NAME}/${LV_NAME} already exists; reusing."
    fi
    mkdir -p "${MOUNT_DIR}"
    if ! grep -qsE "^${LV_DEV}[[:space:]]+${MOUNT_DIR}[[:space:]]" /etc/fstab; then
        echo "${LV_DEV} ${MOUNT_DIR} ext4 defaults,noatime,nofail 0 2" >> /etc/fstab
    fi
    if ! mountpoint -q "${MOUNT_DIR}"; then
        mount "${MOUNT_DIR}"
    fi
    check_mount_not_root
}

CT_CREATED=0
cleanup_ct() {
    if [[ "${CT_CREATED}" == "1" ]]; then
        echo "  Cleaning up export CT ${EXPORT_CT}..."
        pct stop "${EXPORT_CT}" >/dev/null 2>&1 || true
        pct destroy "${EXPORT_CT}" --purge >/dev/null 2>&1 || true
        CT_CREATED=0
    fi
}

model_size_ok() { # model_size_ok <bytes>
    local s="$1"
    (( s % PAD_ALIGN == 0 )) && (( s >= MIN_MODEL_GIB * GIB ))
}

phase_export() {
    echo "[export] ${HF_REPO} -> ${MODEL_BIN}..."
    [[ -f "${EXPORT_SCRIPT}" ]] || die "export_moe_q4.py not found at '${EXPORT_SCRIPT}'."
    check_mount_not_root
    check_existing_vm
    # Scratch dir for streamed HF shards lives on the big LV, never on the small root FS.
    mkdir -p "${MOUNT_DIR}/.tmp"
    export TMPDIR="${MOUNT_DIR}/.tmp"

    if [[ "${FORCE_EXPORT}" == "1" ]]; then
        rm -f "${MODEL_DONE}"
    fi

    local skip=0 existing avail_gib size
    if [[ -f "${MODEL_BIN}" && -f "${MODEL_DONE}" ]]; then
        existing="$(stat -c '%s' "${MODEL_BIN}")"
        if model_size_ok "${existing}"; then skip=1; fi
    fi

    if [[ "${skip}" == "1" ]]; then
        echo "  ${MODEL_BIN} and ${MODEL_DONE} exist and size is sane; skipping export (FORCE_EXPORT=1 to redo)."
        return 0
    fi
    if [[ -f "${MODEL_BIN}" ]]; then
        echo "  ${MODEL_BIN} has no valid completion marker (interrupted export?); re-exporting."
    fi
    avail_gib=$(( $(df -P -B1 "${MOUNT_DIR}" | awk 'NR==2 {print $4}') / GIB ))
    (( avail_gib >= MODEL_EST_GIB + 10 )) || die "only ${avail_gib} GiB free on ${MOUNT_DIR}; need ~$(( MODEL_EST_GIB + 10 )) GiB (model + shards)."

    trap cleanup_ct EXIT
    if python3 -c "import numpy, requests" >/dev/null 2>&1; then
        python3 -u "${EXPORT_SCRIPT}" \
            --hf-repo "${HF_REPO}" \
            --out "${MODEL_BIN}" \
            --tmp-dir "${MOUNT_DIR}/.tmp" \
            --workers "${WORKERS}" \
            --pad-align "${PAD_ALIGN}" \
            --max-seq-len "${MAX_SEQ_LEN}"
    else
        echo "  python3-numpy/requests missing on host; exporting inside temporary CT ${EXPORT_CT}."
        check_ct_storage
        if pct status "${EXPORT_CT}" >/dev/null 2>&1 || qm status "${EXPORT_CT}" >/dev/null 2>&1; then
            die "ID ${EXPORT_CT} already exists (CT or VM); refusing to reuse/destroy it. Set EXPORT_CT to a free ID."
        fi
        pct create "${EXPORT_CT}" "${CT_TEMPLATE}" \
            --hostname aios-export \
            --cores "${WORKERS}" \
            --memory 16384 \
            --rootfs "${CT_STORAGE}:${CT_ROOTFS_GB}" \
            --net0 name=eth0,bridge=vmbr0,ip=dhcp \
            --mp0 "${MOUNT_DIR},mp=${MOUNT_DIR}" \
            --unprivileged 0
        CT_CREATED=1
        pct start "${EXPORT_CT}"
        echo "  Waiting for CT ${EXPORT_CT} network..."
        local net_ok=0 _
        for _ in $(seq 1 30); do
            if pct exec "${EXPORT_CT}" -- getent hosts deb.debian.org >/dev/null 2>&1; then
                net_ok=1
                break
            fi
            sleep 2
        done
        [[ "${net_ok}" == "1" ]] || die "CT ${EXPORT_CT} has no network (deb.debian.org unresolved after ~60 s)."
        pct exec "${EXPORT_CT}" -- bash -c "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-numpy python3-requests curl ca-certificates"
        # Copied at run time from the repo checkout (EXPORT_SCRIPT), never embedded here.
        pct push "${EXPORT_CT}" "${EXPORT_SCRIPT}" /root/export_moe_q4.py
        pct exec "${EXPORT_CT}" -- env "TMPDIR=${MOUNT_DIR}/.tmp" python3 -u /root/export_moe_q4.py \
            --hf-repo "${HF_REPO}" \
            --out "${MODEL_BIN}" \
            --tmp-dir "${MOUNT_DIR}/.tmp" \
            --workers "${WORKERS}" \
            --pad-align "${PAD_ALIGN}" \
            --max-seq-len "${MAX_SEQ_LEN}"
        cleanup_ct
    fi

    size="$(stat -c '%s' "${MODEL_BIN}")"
    (( size % PAD_ALIGN == 0 )) || die "Exported model size (${size}) is not aligned to ${PAD_ALIGN} bytes."
    (( size >= MIN_MODEL_GIB * GIB )) || die "Exported model is only ${size} bytes (< ${MIN_MODEL_GIB} GiB); not marking done."
    # Marker only after a successful exporter exit AND the size checks.
    : > "${MODEL_DONE}"
    echo "  Model ${MODEL_BIN} (${size} bytes). Marker ${MODEL_DONE} written."
}

phase_vm() {
    echo "[vm] Creating Proxmox VM ${VMID} (${VM_NAME}); it is NOT started by this script..."
    [[ -f "${MODEL_BIN}" && -f "${MODEL_DONE}" ]] || die "${MODEL_BIN} or ${MODEL_DONE} missing; run the export phase first."
    FILE_SIZE="$(stat -c '%s' "${MODEL_BIN}")"
    model_size_ok "${FILE_SIZE}" || die "Model size ${FILE_SIZE} is not aligned to ${PAD_ALIGN} or is below ${MIN_MODEL_GIB} GiB."
    check_existing_vm
    check_host_memory
    compute_nvdimm_addr
    check_nvdimm_addr

    # Pattern follows the existing VMs (memory-backend-file share=off prealloc=on, unarmed nvdimm, pinned addr).
    local qemu_args="-machine pc,nvdimm=on -m ${VM_MEMORY_MB},slots=${VM_NVDIMM_SLOTS},maxmem=${VM_MAXMEM} -object memory-backend-file,id=nvmem0,share=off,mem-path=${MODEL_BIN},size=${FILE_SIZE},align=2M,host-nodes=0-1,policy=interleave,prealloc=on,prealloc-threads=12 -device nvdimm,id=nv0,memdev=nvmem0,unarmed=on,addr=${NVDIMM_ADDR}"

    local vm_opts=(
        --name "${VM_NAME}"
        --ostype other
        --cpu host
        --sockets 2
        --cores 6
        --numa 1
        --memory "${VM_MEMORY_MB}"
        --numa0 "cpus=0-5,memory=${VM_NODE_MB},hostnodes=0,policy=bind"
        --numa1 "cpus=6-11,memory=${VM_NODE_MB},hostnodes=1,policy=bind"
        --scsihw virtio-scsi-pci
        --scsi0 "${ISO_STORAGE},media=cdrom"
        --boot order=scsi0
        --balloon 0
        --serial0 socket
        --vga std
        --onboot 0
        --args "${qemu_args}"
    )

    if qm status "${VMID}" >/dev/null 2>&1; then
        echo "  VM ${VMID} already exists; updating configuration."
        qm set "${VMID}" "${vm_opts[@]}"
    else
        qm create "${VMID}" "${vm_opts[@]}"
    fi
    echo "  VM ${VMID} (${VM_NAME}) is provisioned and stopped. Stop Trio 250/252/253/254 only when starting it"
    echo "  (AIOS /mode superman does this); NEVER touch VM 105/106."
}

phase_cleanup() {
    echo "[cleanup] removing temp data and CT ${EXPORT_CT}"
    if pct status "${EXPORT_CT}" >/dev/null 2>&1; then
        if pct config "${EXPORT_CT}" | grep -q '^hostname: aios-export$'; then
            pct stop "${EXPORT_CT}" >/dev/null 2>&1 || true
            pct destroy "${EXPORT_CT}" --purge
        else
            die "CT ${EXPORT_CT} exists but is not the aios-export CT; not destroying it."
        fi
    fi
    if mountpoint -q "${MOUNT_DIR}"; then
        check_mount_not_root
        rm -rf "${MOUNT_DIR:?}/.tmp"
        fstrim -v "${MOUNT_DIR}" || warn "fstrim failed (the thin pool may keep the freed temp space)."
    fi
}

case "${PHASE}" in
    preflight) phase_preflight ;;
    provision) phase_provision ;;
    export)    phase_export ;;
    vm)        phase_vm ;;
    cleanup)   phase_cleanup ;;
    all)
        check_existing_vm
        phase_preflight
        phase_provision
        phase_export
        phase_vm
        echo "Done. Run '$0 cleanup' to remove .tmp and fstrim. Switch with AIOS CLI: /mode superman"
        ;;
    *) die "unknown phase '${PHASE}' (preflight|provision|export|vm|cleanup|all)." ;;
esac
