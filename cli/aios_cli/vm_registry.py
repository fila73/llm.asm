"""Registry of bare-metal AIOS Proxmox VMs and default system prompt."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_SYSTEM_PROMPT = (
    "Reply in the user's language. Be direct, concise, and factual. "
    "No filler, no pleasantries, no unsolicited follow-ups, suggestions, or offers to help. "
    "Do not lecture."
)
SYSTEM_PROMPT_AUTO = "__role__"

_COORDINATOR_SYSTEM_PROMPT = (
    "Reply in the user's language (even after English tool outputs). "
    "Be direct, concise, no filler or unsolicited offers. "
    "When delegating via ask_vm, always pass files=[...] or full code. "
    "Summarize the final result and created file paths."
)
_CODER_SYSTEM_PROMPT = (
    "Be direct and concise. Write clean, defensive code handling edge cases "
    "(bool/float in int functions, math.isqrt, bounds, empty inputs) "
    "and accompanying pytest tests in scratch/ when asked."
)
_ARCHITECT_SYSTEM_PROMPT = (
    "Act as a skeptical senior reviewer. Explicitly check type errors "
    "(bool subclass of int), precision/overflow (int(n**0.5) vs math.isqrt), "
    "edge cases, complexity, and missing tests; never rubber-stamp buggy code."
)

_VM_SHORT_TAGS: dict[int, str] = {
    250: "fast",
    252: "chat",
    253: "coder",
    254: "next",
    255: "superman",
}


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
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT
    tool_result_bytes: int = 2048  # default tool-output budget; bounded by prefill time
    default_timeout: float = 120.0  # serial idle timeout (s); matches the old transport default
    max_total_timeout: float = 1800.0  # hard cap for one serial turn (s)
    start_timeout: int = 300  # `qm start --timeout` (s); matches the old hard-coded value
    stop_timeout: int = 30  # `qm stop --timeout` (s); matches the old default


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
        tool_result_bytes=760,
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
        default_system_prompt=_COORDINATOR_SYSTEM_PROMPT,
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
        default_system_prompt=_CODER_SYSTEM_PROMPT,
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
        default_system_prompt=_ARCHITECT_SYSTEM_PROMPT,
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
        # ~0.6-0.8 tok/s: 150-token prefill is ~200-250 s of silence before the first token.
        default_timeout=600.0,
        max_total_timeout=3600.0,
        # qm start preallocates a 126 GiB NVDIMM (5-10 min); qm stop frees it.
        start_timeout=900,
        stop_timeout=120,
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


def get_default_system_prompt(vmid: int) -> str:
    """Return the role-tailored default system prompt for `vmid`."""
    profile = VM_REGISTRY.get(vmid)
    return profile.default_system_prompt if profile is not None else DEFAULT_SYSTEM_PROMPT


def get_vm_short_tag(vmid: int) -> str:
    """Return a short human-readable routing tag for `vmid`."""
    return _VM_SHORT_TAGS.get(vmid, str(vmid))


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
