"""Registry of bare-metal AIOS Proxmox VMs and default system prompt."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_SYSTEM_PROMPT = (
    "Reply in the user's language. Be direct, concise, and factual. "
    "No filler, no pleasantries, no unsolicited follow-ups, suggestions, or offers to help. "
    "Do not lecture."
)


@dataclass(frozen=True, slots=True)
class VmProfile:
    """Metadata for a configured bare-metal AIOS Proxmox VM."""

    vmid: int
    name: str
    model: str
    role: str
    aliases: tuple[str, ...]
    mode_group: str
    approx_ram_gb: float
    ctx_max: int = 40960


VM_PROFILES: tuple[VmProfile, ...] = (
    VmProfile(
        vmid=250,
        name="asm-llm-os",
        model="Qwen3-0.6B",
        role="fast",
        aliases=("250", "small", "0.6b"),
        mode_group="small",
        approx_ram_gb=3.0,
        ctx_max=2048,
    ),
    VmProfile(
        vmid=252,
        name="asm-llm-30b-instruct",
        model="Qwen3-30B-A3B-Instruct-2507",
        role="general",
        aliases=("252", "chat", "instruct", "30b"),
        mode_group="trio",
        approx_ram_gb=24.5,
        ctx_max=40960,
    ),
    VmProfile(
        vmid=253,
        name="asm-llm-30b-coder",
        model="Qwen3-Coder-30B-A3B-Instruct",
        role="coder",
        aliases=("253", "coder"),
        mode_group="trio",
        approx_ram_gb=24.5,
        ctx_max=40960,
    ),
    VmProfile(
        vmid=254,
        name="asm-llm-next-80b",
        model="Qwen3-Next-80B-A3B-Instruct",
        role="architect",
        aliases=("254", "next", "80b"),
        mode_group="trio",
        approx_ram_gb=52.0,
        ctx_max=40960,
    ),
    VmProfile(
        vmid=255,
        name="asm-llm-235b-superman",
        model="Qwen3-235B-A22B-Instruct-2507",
        role="superman",
        aliases=("255", "superman", "235b"),
        mode_group="superman",
        approx_ram_gb=140.0,
        ctx_max=40960,
    ),
)

VM_REGISTRY: dict[int, VmProfile] = {profile.vmid: profile for profile in VM_PROFILES}

_ALIAS_INDEX: dict[str, VmProfile] = {}
for _profile in VM_PROFILES:
    _ALIAS_INDEX[str(_profile.vmid)] = _profile
    _ALIAS_INDEX[_profile.name.lower()] = _profile
    _ALIAS_INDEX[_profile.role.lower()] = _profile
    for _alias in _profile.aliases:
        _ALIAS_INDEX[_alias.lower()] = _profile


def get_vm_profile(vmid: int) -> VmProfile | None:
    """Return the `VmProfile` for `vmid`, or `None` if unregistered."""
    return VM_REGISTRY.get(vmid)


def list_vm_profiles() -> list[VmProfile]:
    """Return all registered VM profiles ordered by VMID."""
    return list(VM_PROFILES)


def resolve_vm_target(spec: str | int) -> VmProfile:
    """Resolve a VMID, alias, role, or VM name to a `VmProfile`."""
    if isinstance(spec, int):
        profile = VM_REGISTRY.get(spec)
        if profile is None:
            raise ValueError(f"Unknown VM target: {spec!r}")
        return profile

    if not isinstance(spec, str):
        raise ValueError(f"Unknown VM target: {spec!r}")

    key = spec.strip().lstrip("@").lower()
    if not key:
        raise ValueError(f"Unknown VM target: {spec!r}")

    profile = _ALIAS_INDEX.get(key)
    if profile is not None:
        return profile

    if key.isdigit():
        vmid = int(key)
        if vmid in VM_REGISTRY:
            return VM_REGISTRY[vmid]

    raise ValueError(f"Unknown VM target: {spec!r}")
