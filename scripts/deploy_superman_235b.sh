#!/usr/bin/env bash
# Provision storage, export Qwen3-235B-A22B-Instruct-2507 (.asmbin v3), and create Proxmox VM 255 (stopped by default).
set -euo pipefail

VG_NAME="${VG_NAME:-jedna}"
THIN_POOL="${THIN_POOL:-jedna/jedna}"
LV_NAME="${LV_NAME:-vm-superman-235b}"
LV_SIZE="${LV_SIZE:-140G}"
MOUNT_DIR="${MOUNT_DIR:-/mnt/aios-superman}"
MODEL_BIN="${MODEL_BIN:-${MOUNT_DIR}/qwen3-235b-a22b-q4.asmbin}"

HF_REPO="${HF_REPO:-Qwen/Qwen3-235B-A22B-Instruct-2507}"
WORKERS="${WORKERS:-8}"
PAD_ALIGN="${PAD_ALIGN:-2097152}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-40960}"

VMID="${VMID:-255}"
VM_NAME="${VM_NAME:-asm-llm-235b-superman}"
ISO_STORAGE="${ISO_STORAGE:-local:iso/asm-llm-30b-os.iso}"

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

echo "[1/4] Provisioning ${LV_SIZE} thin LV ${VG_NAME}/${LV_NAME} on pool ${THIN_POOL}..."
LV_DEV="/dev/${VG_NAME}/${LV_NAME}"
if ! lvs "${VG_NAME}/${LV_NAME}" >/dev/null 2>&1; then
    lvcreate -V "${LV_SIZE}" -T "${THIN_POOL}" -n "${LV_NAME}"
    mkfs.ext4 -F "${LV_DEV}"
else
    echo "  LV ${VG_NAME}/${LV_NAME} already exists; reusing."
fi

mkdir -p "${MOUNT_DIR}"
if ! grep -qsE "^${LV_DEV}[[:space:]]+${MOUNT_DIR}[[:space:]]" /etc/fstab; then
    echo "${LV_DEV} ${MOUNT_DIR} ext4 defaults,noatime 0 2" >> /etc/fstab
fi
if ! mountpoint -q "${MOUNT_DIR}"; then
    mount "${MOUNT_DIR}"
fi

echo "[2/4] Exporting ${HF_REPO} -> ${MODEL_BIN}..."
python3 "${EXPORT_SCRIPT}" \
    --hf-repo "${HF_REPO}" \
    --output "${MODEL_BIN}" \
    --workers "${WORKERS}" \
    --pad-align "${PAD_ALIGN}" \
    --max-seq-len "${MAX_SEQ_LEN}"

FILE_SIZE="$(stat -c '%s' "${MODEL_BIN}")"
if (( FILE_SIZE % PAD_ALIGN != 0 )); then
    echo "ERROR: Exported model size (${FILE_SIZE}) is not aligned to ${PAD_ALIGN} bytes." >&2
    exit 1
fi
echo "  Exported ${MODEL_BIN} (${FILE_SIZE} bytes)."

echo "[3/4] Creating Proxmox VM ${VMID} (${VM_NAME})..."
QEMU_ARGS="-machine pc,nvdimm=on -m 8192,slots=4,maxmem=160G -object memory-backend-file,id=nvmem0,share=off,mem-path=${MODEL_BIN},size=${FILE_SIZE},align=2M,host-nodes=0-1,policy=interleave,prealloc=on,prealloc-threads=12 -device nvdimm,id=nv0,memdev=nvmem0,addr=0x400000000"

if qm status "${VMID}" >/dev/null 2>&1; then
    echo "  VM ${VMID} already exists; updating configuration."
    qm set "${VMID}" \
        --name "${VM_NAME}" \
        --ostype other \
        --cpu host \
        --sockets 2 \
        --cores 6 \
        --numa 1 \
        --memory 8192 \
        --numa0 "cpus=0-5,memory=4096,hostnodes=0,policy=bind" \
        --numa1 "cpus=6-11,memory=4096,hostnodes=1,policy=bind" \
        --boot order=ide2 \
        --ide2 "${ISO_STORAGE},media=cdrom" \
        --serial0 socket \
        --vga std \
        --onboot 0 \
        --args "${QEMU_ARGS}"
else
    qm create "${VMID}" \
        --name "${VM_NAME}" \
        --ostype other \
        --cpu host \
        --sockets 2 \
        --cores 6 \
        --numa 1 \
        --memory 8192 \
        --numa0 "cpus=0-5,memory=4096,hostnodes=0,policy=bind" \
        --numa1 "cpus=6-11,memory=4096,hostnodes=1,policy=bind" \
        --boot order=ide2 \
        --ide2 "${ISO_STORAGE},media=cdrom" \
        --serial0 socket \
        --vga std \
        --onboot 0 \
        --args "${QEMU_ARGS}"
fi

echo "[4/4] Done. VM ${VMID} (${VM_NAME}) is provisioned and stopped by default."
echo "Switch to Superman mode from AIOS CLI with: /mode superman"
