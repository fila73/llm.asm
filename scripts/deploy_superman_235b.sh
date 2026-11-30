#!/usr/bin/env bash
# Provision storage, export Qwen3-235B-A22B-Instruct-2507 (.asmbin v3), and create Proxmox VM 255 (stopped by default).
set -euo pipefail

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
# Guest RAM (MiB), split evenly over the 2 NUMA nodes. 12288 MiB + MAX_SEQ_LEN=40960 is NOT live-verified;
# fallback: VM_MEMORY_MB=16384 (VM_MAXMEM must still cover model ~126 GiB + guest RAM).
VM_MEMORY_MB="${VM_MEMORY_MB:-12288}"
VM_NODE_MB="${VM_NODE_MB:-$((VM_MEMORY_MB / 2))}"
VM_MAXMEM="${VM_MAXMEM:-160G}"
FORCE_EXPORT="${FORCE_EXPORT:-0}"
FORCE_RECONFIGURE="${FORCE_RECONFIGURE:-0}"

EXPORT_CT="${EXPORT_CT:-251}"
CT_TEMPLATE="${CT_TEMPLATE:-local:vztmpl/debian-12-standard_12.12-1_amd64.tar.zst}"
CT_STORAGE="${CT_STORAGE:-local-lvm}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_EXPORT="${SCRIPT_DIR}/../llm.asm/scripts/export_moe_q4.py"
if [[ -f "${DEFAULT_EXPORT}" ]]; then
    EXPORT_SCRIPT="${EXPORT_SCRIPT:-${DEFAULT_EXPORT}}"
else
    EXPORT_SCRIPT="${EXPORT_SCRIPT:-/root/AIOS/llm.asm/scripts/export_moe_q4.py}"
fi

if [[ ! -f "${EXPORT_SCRIPT}" ]]; then
    echo "ERROR: export_moe_q4.py not found at '${EXPORT_SCRIPT}'." >&2
    exit 1
fi

# Refuse to touch an unrelated or running VM. Called before the long export and again before reconfiguring.
check_existing_vm() {
    local current_name
    if ! qm status "${VMID}" >/dev/null 2>&1; then
        return 0
    fi
    current_name="$(qm config "${VMID}" | awk '/^name:/ {print $2}')"
    if [[ "${current_name}" != "${VM_NAME}" && "${FORCE_RECONFIGURE}" != "1" ]]; then
        echo "ERROR: VM ${VMID} exists with name '${current_name}', expected '${VM_NAME}'. Refusing to reconfigure (FORCE_RECONFIGURE=1 to override)." >&2
        exit 1
    fi
    if qm status "${VMID}" | grep -q 'status: running'; then
        echo "ERROR: VM ${VMID} is running; stop it before reconfiguring." >&2
        exit 1
    fi
}
check_existing_vm

echo "[1/4] Provisioning ${LV_SIZE} thin LV ${VG_NAME}/${LV_NAME} on pool ${THIN_POOL}..."
LV_DEV="/dev/${VG_NAME}/${LV_NAME}"
if ! lvs "${VG_NAME}/${LV_NAME}" >/dev/null 2>&1; then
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

echo "[2/4] Exporting ${HF_REPO} -> ${MODEL_BIN}..."
# Scratch dir for streamed HF shards lives on the big LV, not on the small root FS.
mkdir -p "${MOUNT_DIR}/.tmp"

MODEL_DONE="${MODEL_BIN}.done"
if [[ "${FORCE_EXPORT}" == "1" ]]; then
    rm -f "${MODEL_DONE}"
fi

SKIP_EXPORT=0
if [[ -f "${MODEL_BIN}" && -f "${MODEL_DONE}" ]]; then
    EXISTING_SIZE="$(stat -c '%s' "${MODEL_BIN}")"
    if (( EXISTING_SIZE % PAD_ALIGN == 0 )); then
        SKIP_EXPORT=1
    fi
fi

CT_CREATED=0
cleanup_ct() {
    if [[ "${CT_CREATED}" == "1" ]]; then
        echo "  Cleaning up export CT ${EXPORT_CT}..."
        pct stop "${EXPORT_CT}" >/dev/null 2>&1 || true
        pct destroy "${EXPORT_CT}" --purge >/dev/null 2>&1 || true
        CT_CREATED=0
    fi
}
trap cleanup_ct EXIT

if [[ "${SKIP_EXPORT}" == "1" ]]; then
    echo "  ${MODEL_BIN} and ${MODEL_DONE} exist and size is aligned; skipping export (FORCE_EXPORT=1 to redo)."
else
    if [[ -f "${MODEL_BIN}" ]]; then
        echo "  ${MODEL_BIN} has no valid completion marker (interrupted export?); re-exporting."
    fi
    if python3 -c "import numpy, requests" >/dev/null 2>&1; then
        python3 "${EXPORT_SCRIPT}" \
            --hf-repo "${HF_REPO}" \
            --out "${MODEL_BIN}" \
            --tmp-dir "${MOUNT_DIR}/.tmp" \
            --workers "${WORKERS}" \
            --pad-align "${PAD_ALIGN}" \
            --max-seq-len "${MAX_SEQ_LEN}"
    else
        echo "  python3-numpy/requests missing on host; exporting inside temporary CT ${EXPORT_CT}."
        if pct status "${EXPORT_CT}" >/dev/null 2>&1; then
            echo "ERROR: CT ${EXPORT_CT} already exists; refusing to reuse/destroy it. Set EXPORT_CT to a free ID." >&2
            exit 1
        fi
        pct create "${EXPORT_CT}" "${CT_TEMPLATE}" \
            --hostname aios-export \
            --cores "${WORKERS}" \
            --memory 16384 \
            --rootfs "${CT_STORAGE}:8" \
            --net0 name=eth0,bridge=vmbr0,ip=dhcp \
            --mp0 "${MOUNT_DIR},mp=${MOUNT_DIR}" \
            --unprivileged 0
        CT_CREATED=1
        pct start "${EXPORT_CT}"
        echo "  Waiting for CT ${EXPORT_CT} network..."
        NET_OK=0
        for _ in $(seq 1 30); do
            if pct exec "${EXPORT_CT}" -- getent hosts deb.debian.org >/dev/null 2>&1; then
                NET_OK=1
                break
            fi
            sleep 2
        done
        if [[ "${NET_OK}" != "1" ]]; then
            echo "ERROR: CT ${EXPORT_CT} has no network (deb.debian.org unresolved after ~60 s)." >&2
            exit 1
        fi
        pct exec "${EXPORT_CT}" -- bash -c "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-numpy python3-requests"
        pct push "${EXPORT_CT}" "${EXPORT_SCRIPT}" /root/export_moe_q4.py
        pct exec "${EXPORT_CT}" -- python3 /root/export_moe_q4.py \
            --hf-repo "${HF_REPO}" \
            --out "${MODEL_BIN}" \
            --tmp-dir "${MOUNT_DIR}/.tmp" \
            --workers "${WORKERS}" \
            --pad-align "${PAD_ALIGN}" \
            --max-seq-len "${MAX_SEQ_LEN}"
        cleanup_ct
    fi
fi

FILE_SIZE="$(stat -c '%s' "${MODEL_BIN}")"
if (( FILE_SIZE % PAD_ALIGN != 0 )); then
    echo "ERROR: Exported model size (${FILE_SIZE}) is not aligned to ${PAD_ALIGN} bytes." >&2
    exit 1
fi
if [[ "${SKIP_EXPORT}" != "1" ]]; then
    # Marker only after a successful export AND the alignment check.
    : > "${MODEL_DONE}"
fi
echo "  Model ${MODEL_BIN} (${FILE_SIZE} bytes)."

echo "[3/4] Creating Proxmox VM ${VMID} (${VM_NAME})..."
QEMU_ARGS="-machine pc,nvdimm=on -m ${VM_MEMORY_MB},slots=4,maxmem=${VM_MAXMEM} -object memory-backend-file,id=nvmem0,share=off,mem-path=${MODEL_BIN},size=${FILE_SIZE},align=2M,host-nodes=0-1,policy=interleave,prealloc=on,prealloc-threads=12 -device nvdimm,id=nv0,memdev=nvmem0,addr=0x400000000"

VM_OPTS=(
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
    --args "${QEMU_ARGS}"
)

if qm status "${VMID}" >/dev/null 2>&1; then
    check_existing_vm
    echo "  VM ${VMID} already exists; updating configuration."
    qm set "${VMID}" "${VM_OPTS[@]}"
else
    qm create "${VMID}" "${VM_OPTS[@]}"
fi

echo "[4/4] Done. VM ${VMID} (${VM_NAME}) is provisioned and stopped by default."
echo "Switch to Superman mode from AIOS CLI with: /mode superman"
