"""Serial socket over SSH transport and protocol utilities for asm-llm OS."""

from __future__ import annotations

import base64
import codecs
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .vm_registry import get_vm_profile


@dataclass(slots=True)
class TurnStats:
    """Telemetry metrics emitted by the bare-metal kernel after a turn."""

    prefill_tok: int = 0
    prefill_ms: float = 0.0
    prefill_tps: float = 0.0
    decode_tok: int = 0
    decode_ms: float = 0.0
    decode_tps: float = 0.0
    cores: int = 0
    ctx_used: int = 0
    ctx_max: int = 0


@dataclass(slots=True)
class TurnResult:
    """Completed response from a single serial command or prompt turn."""

    answer: str
    raw_text: str
    stats: TurnStats | None = None
    elapsed_s: float = 0.0


class SerialTransport(Protocol):
    """Abstract transport interface for communicating with the bare-metal VM."""

    host: str
    user: str
    vmid: int

    def send_line(
        self,
        line: str,
        on_chunk: Callable[[str], None] | None = None,
    ) -> TurnResult: ...

    def clone_for_vm(self, vmid: int) -> "SerialTransport": ...

    def vm_status(self) -> str: ...


class ProxmoxControllerProtocol(Protocol):
    """Interface for querying and managing Proxmox VE VMs."""

    host: str
    user: str

    def list_vms(self) -> dict[int, dict[str, Any]]: ...

    def host_free_mem_gb(self) -> float: ...

    def start_vm(self, vmid: int) -> None: ...

    def stop_vm(self, vmid: int, timeout_s: int | None = None) -> None: ...


def parse_qm_list(output: str) -> dict[int, dict[str, Any]]:
    """Parse `qm list` output into `{vmid: {vmid, name, status, mem_mb}}`."""
    vms: dict[int, dict[str, Any]] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.upper().startswith("VMID"):
            continue
        parts = line.split()
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        vmid = int(parts[0])
        name = parts[1]
        status = parts[2].lower()
        try:
            mem_mb = int(float(parts[3]))
        except ValueError:
            mem_mb = 0
        vms[vmid] = {
            "vmid": vmid,
            "name": name,
            "status": status,
            "mem_mb": mem_mb,
        }
    return vms


def parse_free_mem_gb(output: str) -> float:
    """Parse `free -m` output and return available (or free) host memory in GiB."""
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line.startswith("Mem:"):
            continue
        parts = line.split()
        # `Mem: total used free shared buff/cache available`
        if len(parts) >= 7:
            mem_mb = float(parts[6])
        elif len(parts) >= 4:
            mem_mb = float(parts[3])
        else:
            raise ValueError(f"Unexpected free -m Mem line: {line!r}")
        return round(mem_mb / 1024.0, 2)
    raise ValueError("Could not find 'Mem:' line in free -m output")


class ProxmoxController:
    """SSH-based controller for Proxmox VE `qm` and host memory queries."""

    def __init__(
        self,
        host: str = "10.0.1.63",
        user: str = "root",
        timeout: float = 15.0,
    ) -> None:
        self.host = host
        self.user = user
        self.timeout = timeout

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"

    def _ssh_run(self, remote_cmd: list[str], timeout: float | None = None) -> str:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            self.target,
            *remote_cmd,
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout if timeout is not None else self.timeout,
        )
        if res.returncode != 0:
            err = res.stderr.strip() or res.stdout.strip()
            raise RuntimeError(
                f"Proxmox command {' '.join(remote_cmd)!r} failed (exit {res.returncode}): {err}"
            )
        return res.stdout

    def list_vms(self) -> dict[int, dict[str, Any]]:
        """Run `qm list` on the Proxmox host and parse VM metadata."""
        out = self._ssh_run(["qm", "list"])
        return parse_qm_list(out)

    def host_free_mem_gb(self) -> float:
        """Run `free -m` on the Proxmox host and return available GiB."""
        out = self._ssh_run(["free", "-m"])
        return parse_free_mem_gb(out)

    def start_vm(self, vmid: int) -> None:
        """Start a Proxmox VM via `qm start <vmid> --timeout <profile start_timeout>`.

        The ssh call gets 10 s more than qm itself so qm reports its own failure first.
        """
        profile = get_vm_profile(vmid)
        start_timeout = profile.start_timeout if profile is not None else 300
        self._ssh_run(
            ["qm", "start", str(vmid), "--timeout", str(start_timeout)],
            timeout=max(start_timeout + 10.0, self.timeout),
        )

    def stop_vm(self, vmid: int, timeout_s: int | None = None) -> None:
        """Stop a Proxmox VM via `qm stop <vmid>` (default timeout from its profile)."""
        if timeout_s is None:
            profile = get_vm_profile(vmid)
            timeout_s = profile.stop_timeout if profile is not None else 30
        self._ssh_run(
            ["qm", "stop", str(vmid), "--timeout", str(max(1, timeout_s))],
            timeout=max(10.0, float(timeout_s) + 10.0),
        )


class MockProxmoxController:
    """In-memory mock Proxmox controller for offline CLI and unit tests."""

    def __init__(
        self,
        vms: dict[int, dict[str, Any]] | None = None,
        free_mem_gb: float = 180.0,
        host: str = "10.0.1.63",
        user: str = "root",
    ) -> None:
        self.host = host
        self.user = user
        self.free_mem_gb = free_mem_gb
        self.actions: list[tuple[str, int]] = []
        if vms is not None:
            self.vms: dict[int, dict[str, Any]] = {
                vid: dict(info) for vid, info in vms.items()
            }
        else:
            self.vms = {
                250: {"vmid": 250, "name": "asm-llm-os", "status": "stopped", "mem_mb": 2048},
                252: {"vmid": 252, "name": "asm-llm-30b-instruct", "status": "running", "mem_mb": 8192},
                253: {"vmid": 253, "name": "asm-llm-30b-coder", "status": "stopped", "mem_mb": 8192},
                254: {"vmid": 254, "name": "asm-llm-next-80b", "status": "stopped", "mem_mb": 8192},
                255: {"vmid": 255, "name": "asm-llm-235b-superman", "status": "stopped", "mem_mb": 8192},
            }

    def list_vms(self) -> dict[int, dict[str, Any]]:
        return {vid: dict(info) for vid, info in self.vms.items()}

    def host_free_mem_gb(self) -> float:
        return self.free_mem_gb

    def start_vm(self, vmid: int) -> None:
        if vmid not in self.vms:
            raise RuntimeError(f"VM {vmid} does not exist")
        self.vms[vmid]["status"] = "running"
        self.actions.append(("start", vmid))

    def stop_vm(self, vmid: int, timeout_s: int = 30) -> None:
        if vmid not in self.vms:
            raise RuntimeError(f"VM {vmid} does not exist")
        self.vms[vmid]["status"] = "stopped"
        self.actions.append(("stop", vmid))


_PREFILL_RE = re.compile(
    r"\[asm-llm-os\]\s+prefill:\s*(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)"
)
_DECODE_RE = re.compile(
    r"\[asm-llm-os\]\s+decode\s*:\s*(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s,\s*cores=(\d+)\)\s*ctx=(\d+)/(\d+)"
)
_TELEMETRY_LINE_RE = re.compile(r"^\[asm-llm-os\]\s+(?:prefill|decode|boot)\s*:.*$")
_PROMPT_MARKER = "asm-llm> "


def parse_stats_lines(text: str) -> TurnStats | None:
    """Parse `[asm-llm-os] prefill:` and `[asm-llm-os] decode :` telemetry lines."""
    prefill_match = _PREFILL_RE.search(text)
    decode_match = _DECODE_RE.search(text)
    if not prefill_match and not decode_match:
        return None

    stats = TurnStats()
    if prefill_match:
        stats.prefill_tok = int(prefill_match.group(1))
        stats.prefill_ms = float(prefill_match.group(2))
        stats.prefill_tps = float(prefill_match.group(3))
    if decode_match:
        stats.decode_tok = int(decode_match.group(1))
        stats.decode_ms = float(decode_match.group(2))
        stats.decode_tps = float(decode_match.group(3))
        stats.cores = int(decode_match.group(4))
        stats.ctx_used = int(decode_match.group(5))
        stats.ctx_max = int(decode_match.group(6))
    return stats


SERIAL_MAX_BYTES = 16383  # OS LINE_BUF_SIZE 16384 minus the terminating NUL
SERIAL_SEND_CHUNK = 64
SERIAL_ECHO_WINDOW = 256
SERIAL_ECHO_STALL = 10.0
# The guest prints nothing while it prefills the line it just received, so the idle
# timeout must allow for it. ~50 s/KiB was estimated on VM 252; 120 leaves margin for
# the slower VMs (not measured there).
SERIAL_PREFILL_S_PER_KIB = 120.0


def prepare_serial_line(prompt: str, max_bytes: int = SERIAL_MAX_BYTES) -> tuple[str, bool, bool]:
    """Normalize a prompt into a single UTF-8 line capped at `max_bytes`.

    Replaces internal CR/LF sequences with a single space, strips other ASCII
    control characters (< 0x20), and truncates cleanly on a UTF-8 character
    boundary if the encoded length exceeds `max_bytes`.

    Returns:
        `(line_str, was_multiline, was_truncated)`
    """
    was_multiline = "\n" in prompt or "\r" in prompt
    normalized = prompt.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    cleaned = "".join(ch for ch in normalized if ord(ch) >= 0x20 and ord(ch) != 0x7F)
    encoded = cleaned.encode("utf-8")
    if len(encoded) <= max_bytes:
        return cleaned, was_multiline, False

    cut = max_bytes
    while cut > 0:
        try:
            truncated = encoded[:cut].decode("utf-8")
            return truncated, was_multiline, True
        except UnicodeDecodeError:
            cut -= 1
    return "", was_multiline, True


_TELEMETRY_PREFIX = "[asm-llm-os]"


def _is_partial_line_marker(tail: str) -> bool:
    """Return True if an unterminated trailing segment could be telemetry or prompt."""
    if not tail:
        return False
    stripped = tail.lstrip()
    if not stripped:
        return False
    return (
        _TELEMETRY_PREFIX.startswith(stripped)
        or stripped.startswith(_TELEMETRY_PREFIX)
        or _PROMPT_MARKER.startswith(stripped)
        or stripped.startswith(_PROMPT_MARKER)
    )


def clean_serial_output(
    raw_text: str, sent_line: str, streaming: bool = False
) -> tuple[str, TurnStats | None]:
    """Extract clean answer text and telemetry stats from raw serial output."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    if sent_line:
        if text.startswith(sent_line):
            text = text[len(sent_line) :]
            if text.startswith("\n"):
                text = text[1:]
        elif streaming and sent_line.startswith(text):
            return "", None

    if streaming and "\n" in text:
        head, tail = text.rsplit("\n", 1)
        if _is_partial_line_marker(tail):
            text = head
    elif streaming and _is_partial_line_marker(text):
        return "", None

    if text.endswith(_PROMPT_MARKER):
        text = text[: -len(_PROMPT_MARKER)]
    elif _PROMPT_MARKER in text:
        idx = text.rfind(_PROMPT_MARKER)
        if text[idx + len(_PROMPT_MARKER) :].strip() == "":
            text = text[:idx]

    stats = parse_stats_lines(text)
    kept_lines: list[str] = []
    for line in text.split("\n"):
        if _TELEMETRY_LINE_RE.match(line.strip()):
            continue
        kept_lines.append(line)

    if streaming:
        # Hold trailing newlines so a trailing `\n` before `[asm-llm-os]` isn't flushed early
        answer = "\n".join(kept_lines).strip("\n")
    else:
        answer = "\n".join(kept_lines).strip("\n")
    return answer, stats


def _build_remote_relay_script(
    vmid: int,
    payload_b64: str,
    timeout: float,
    max_total_timeout: float = 1800.0,
    prefill_allowance: float = 0.0,
) -> str:
    """Build a self-contained Python UNIX-socket relay script for Proxmox host.

    `prefill_allowance` seconds of silence after the send are tolerated on top of the
    idle `timeout` (the guest is silent during prefill); the total timeout still applies.
    """
    sock_path = f"/var/run/qemu-server/{vmid}.serial0"
    return f"""
import base64, select, socket, sys, time

sock_path = {sock_path!r}
payload = base64.b64decode({payload_b64!r})
idle_timeout = {timeout!r}
max_total_timeout = {max_total_timeout!r}
prefill_allowance = {float(prefill_allowance)!r}

sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.settimeout(5.0)
sock.connect(sock_path)

# Drain any stale buffered bytes briefly before sending our line.
sock.setblocking(False)
drain_deadline = time.monotonic() + 0.05
while time.monotonic() < drain_deadline:
    r, _, _ = select.select([sock], [], [], 0.01)
    if not r:
        break
    try:
        stale = sock.recv(4096)
        if not stale:
            break
    except BlockingIOError:
        break

buf = bytearray()
prompt = b"asm-llm> "
out = sys.stdout.buffer

# Chunked, paced send: the guest echoes every byte, so write {SERIAL_SEND_CHUNK} B at a
# time and drain the echo (kept in `buf`/stdout, it is stripped by the caller) so the
# 16550 FIFO and the socket buffers never overrun. If more than {SERIAL_ECHO_WINDOW} B are
# un-echoed, wait for echo progress; no progress for {SERIAL_ECHO_STALL}s -> abort.
CHUNK = {SERIAL_SEND_CHUNK}
ECHO_WINDOW = {SERIAL_ECHO_WINDOW}
ECHO_STALL = {SERIAL_ECHO_STALL!r}
data = payload + b"\\r\\n"
sent = 0
echoed = 0
sock.setblocking(True)
sock.settimeout(idle_timeout)
last_progress = time.monotonic()
while sent < len(data):
    sock.sendall(data[sent:sent + CHUNK])
    sent += min(CHUNK, len(data) - sent)
    while True:
        wait = 0.0 if sent - echoed <= ECHO_WINDOW else 0.2
        r, _, _ = select.select([sock], [], [], wait)
        if r:
            got = sock.recv(4096)
            if not got:
                if sent >= len(data):
                    break  # whole line is out; the read loop below handles EOF
                raise ConnectionError("serial socket closed during send")
            echoed += len(got)
            buf.extend(got)
            out.write(got)
            out.flush()
            last_progress = time.monotonic()
            continue
        if sent - echoed <= ECHO_WINDOW:
            break
        if time.monotonic() - last_progress > ECHO_STALL:
            raise TimeoutError(
                f"Serial echo stalled during send ({{sent}}/{{len(data)}} B sent, {{echoed}} B echoed)"
            )

now = time.monotonic()
# Silence is tolerated until the prefill window is over, then for idle_timeout.
prefill_until = now + prefill_allowance
idle_deadline = prefill_until + idle_timeout
total_deadline = now + max_total_timeout

while True:
    # The prompt may already have arrived while draining echo during the send loop.
    if buf.endswith(prompt) or b"\\n" + prompt in buf[-64:]:
        break
    now = time.monotonic()
    remaining_idle = idle_deadline - now
    remaining_total = total_deadline - now
    if remaining_idle <= 0:
        raise TimeoutError(f"Timed out waiting for asm-llm> output (idle > {{idle_timeout}}s)")
    if remaining_total <= 0:
        raise TimeoutError(f"Timed out waiting for asm-llm> prompt (total > {{max_total_timeout}}s)")
    sock.settimeout(min(remaining_idle, remaining_total, 1.0))
    try:
        chunk = sock.recv(4096)
    except socket.timeout:
        continue
    if not chunk:
        break
    idle_deadline = max(time.monotonic(), prefill_until) + idle_timeout
    buf.extend(chunk)
    out.write(chunk)
    out.flush()
    if buf.endswith(prompt) or b"\\n" + prompt in buf[-64:]:
        break

sock.close()
""".lstrip()


class BareMetalSerialTransport:
    """Ephemeral SSH + UNIX socket transport to Proxmox VM serial0."""

    def __init__(
        self,
        host: str = "10.0.1.63",
        user: str = "root",
        vmid: int = 250,
        timeout: float | None = None,
        max_total_timeout: float | None = None,
    ) -> None:
        """`timeout`/`max_total_timeout` given explicitly are user overrides and win over
        the VM profile (`default_timeout`/`max_total_timeout`); None means use the profile."""
        self.host = host
        self.user = user
        self.vmid = vmid
        self.timeout_override = timeout
        self.max_total_override = max_total_timeout
        profile = get_vm_profile(vmid)
        self.timeout = (
            timeout if timeout is not None else (profile.default_timeout if profile else 120.0)
        )
        total = (
            max_total_timeout
            if max_total_timeout is not None
            else (profile.max_total_timeout if profile else 1800.0)
        )
        # The total cap must never be below the idle timeout.
        self.max_total_timeout = max(total, self.timeout)

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"

    def _ssh_base(self) -> list[str]:
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            self.target,
        ]

    def send_line(
        self,
        line: str,
        on_chunk: Callable[[str], None] | None = None,
    ) -> TurnResult:
        """Send one command/prompt line and stream output until `asm-llm> ` returns."""
        payload_b64 = base64.b64encode(line.encode("utf-8")).decode("ascii")
        prefill_allowance = len(line.encode("utf-8")) / 1024.0 * SERIAL_PREFILL_S_PER_KIB
        script = _build_remote_relay_script(
            self.vmid, payload_b64, self.timeout, self.max_total_timeout, prefill_allowance
        )

        start = time.monotonic()
        proc = subprocess.Popen(
            self._ssh_base() + ["python3", "-u", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None

        proc.stdin.write(script.encode("utf-8"))
        proc.stdin.close()

        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        raw_parts: list[str] = []
        last_streamed = ""

        try:
            while True:
                chunk = proc.stdout.read1(1024) if hasattr(proc.stdout, "read1") else proc.stdout.read(1)
                if not chunk:
                    break
                text_piece = decoder.decode(chunk, final=False)
                if not text_piece:
                    continue
                raw_parts.append(text_piece)
                if on_chunk is not None:
                    current_raw = "".join(raw_parts)
                    clean_so_far, _ = clean_serial_output(
                        current_raw, line, streaming=True
                    )
                    if clean_so_far != last_streamed:
                        last_streamed = clean_so_far
                        on_chunk(clean_so_far)

            tail = decoder.decode(b"", final=True)
            if tail:
                raw_parts.append(tail)

            stderr_bytes = proc.stderr.read()
            returncode = proc.wait(timeout=10)
        except BaseException:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
            raise

        elapsed = time.monotonic() - start
        raw_text = "".join(raw_parts)
        if returncode != 0:
            err = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"SSH serial relay failed (exit {returncode}): {err or 'unknown error'}")

        answer, stats = clean_serial_output(raw_text, line)
        if on_chunk is not None and answer != last_streamed:
            on_chunk(answer)

        return TurnResult(answer=answer, raw_text=raw_text, stats=stats, elapsed_s=elapsed)

    def clone_for_vm(self, vmid: int) -> "BareMetalSerialTransport":
        """Create a transport targeting another VMID on the same Proxmox host."""
        return BareMetalSerialTransport(
            host=self.host,
            user=self.user,
            vmid=vmid,
            timeout=self.timeout_override,
            max_total_timeout=self.max_total_override,
        )

    def vm_status(self) -> str:
        """Query `qm status <vmid>` on the Proxmox host."""
        res = subprocess.run(
            self._ssh_base() + ["qm", "status", str(self.vmid)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode != 0:
            err = res.stderr.strip() or res.stdout.strip()
            raise RuntimeError(f"qm status {self.vmid} failed (exit {res.returncode}): {err}")
        return res.stdout.strip()


class MockTransport:
    """In-memory mock transport for offline CLI development and unit testing."""

    def __init__(
        self,
        host: str = "10.0.1.63",
        user: str = "root",
        vmid: int = 250,
        chunk_delay: float = 0.0,
        status_text: str = "status: running",
        proxmox: MockProxmoxController | None = None,
    ) -> None:
        self.host = host
        self.user = user
        self.vmid = vmid
        self.chunk_delay = chunk_delay
        self.status_text = status_text
        self.sent_lines: list[str] = []
        self.think_enabled: bool = False
        self.temp: float = 0.0
        self.topp: float = 0.95
        self.seed: int = 42
        self.system_prompt: str = ""
        self.ctx_used: int = 0
        self.ctx_max: int = 2048 if vmid == 250 else 40960
        self.canned_responses: list[str] = []
        self.proxmox = proxmox
        self._peers: dict[int, MockTransport] = {vmid: self}

    def clone_for_vm(self, vmid: int) -> "MockTransport":
        """Return or create a persistent peer `MockTransport` sharing this mock cluster."""
        if vmid in self._peers:
            return self._peers[vmid]
        peer = MockTransport(
            host=self.host,
            user=self.user,
            vmid=vmid,
            chunk_delay=self.chunk_delay,
            status_text=self.status_text,
            proxmox=self.proxmox,
        )
        peer._peers = self._peers
        self._peers[vmid] = peer
        return peer

    def vm_status(self) -> str:
        if self.proxmox is not None:
            info = self.proxmox.vms.get(self.vmid)
            if info is not None:
                return f"status: {info['status']}"
        return self.status_text

    def send_line(
        self,
        line: str,
        on_chunk: Callable[[str], None] | None = None,
    ) -> TurnResult:
        self.sent_lines.append(line)
        start = time.monotonic()

        cmd = line.strip()
        if cmd == "/think":
            self.think_enabled = True
            body = "[mode] think=1 (Qwen3 reasoning enabled)"
            stats = None
        elif cmd == "/nothink":
            self.think_enabled = False
            body = "[mode] think=0 (direct answer mode)"
            stats = None
        elif cmd in {"/clear", "/new", "/reset"}:
            self.ctx_used = 0
            body = f"[chat] history cleared (ctx=0/{self.ctx_max})"
            stats = None
        elif cmd == "/help":
            body = "Interactive Bare-Metal Chat (/clear, /think, /nothink, /bench, /halt, /help)"
            stats = None
        elif cmd == "/halt":
            body = "Powering off bare-metal VM..."
            stats = None
        elif cmd == "/system" or cmd.startswith("/system "):
            arg = cmd[7:].strip()
            if arg.lower() in {"off", "clear"}:
                self.system_prompt = ""
                body = "[system] cleared"
            elif arg:
                self.system_prompt = arg
                body = "[system] updated"
            else:
                body = f"[system] {self.system_prompt or '(off)'}"
            stats = None
        elif cmd == "/temp" or cmd.startswith("/temp "):
            arg = cmd[5:].strip()
            if arg:
                try:
                    self.temp = max(0.0, float(arg))
                except ValueError:
                    pass
            mode_lbl = "greedy" if self.temp <= 0.0 else "sampling"
            body = f"[mode] temp={self.temp:.2f} topp={self.topp:.2f} seed={self.seed} ({mode_lbl})"
            stats = None
        elif cmd == "/topp" or cmd.startswith("/topp "):
            arg = cmd[5:].strip()
            if arg:
                try:
                    self.topp = min(1.0, max(0.01, float(arg)))
                except ValueError:
                    pass
            mode_lbl = "greedy" if self.temp <= 0.0 else "sampling"
            body = f"[mode] temp={self.temp:.2f} topp={self.topp:.2f} seed={self.seed} ({mode_lbl})"
            stats = None
        elif cmd == "/seed" or cmd.startswith("/seed "):
            arg = cmd[5:].strip()
            if arg.lower() in {"random", "rand"}:
                self.seed = 987654321
            elif arg.isdigit():
                self.seed = max(1, int(arg))
            mode_lbl = "greedy" if self.temp <= 0.0 else "sampling"
            body = f"[mode] temp={self.temp:.2f} topp={self.topp:.2f} seed={self.seed} ({mode_lbl})"
            stats = None
        else:
            if self.canned_responses:
                body = self.canned_responses.pop(0)
            elif cmd == "/bench":
                body = (
                    "A CPU cache is a small, fast memory close to the processor cores. "
                    "It stores recently accessed data and instructions so the CPU avoids slow main RAM trips. "
                    "Multi-level caches (L1, L2, L3) balance speed and capacity."
                )
            elif self.think_enabled:
                echo_text = line.split(" User: ", 1)[-1]
                body = (
                    f"<think>Analyzing user prompt: {echo_text}</think>\n"
                    f"**Mock response** for `{echo_text}` :rocket:"
                )
            else:
                echo_text = line.split(" User: ", 1)[-1]
                body = f"**Mock response** for `{echo_text}` :rocket:"

            prefill_tok = max(4, len(line.split()) * 2)
            decode_tok = max(8, len(body.split()) * 2)
            self.ctx_used = min(self.ctx_max, self.ctx_used + prefill_tok + decode_tok)
            stats = TurnStats(
                prefill_tok=prefill_tok,
                prefill_ms=120.50,
                prefill_tps=round(prefill_tok / 0.1205, 2),
                decode_tok=decode_tok,
                decode_ms=1850.00,
                decode_tps=11.89,
                cores=6,
                ctx_used=self.ctx_used,
                ctx_max=self.ctx_max,
            )

        raw_chunks = [line + "\r\n"]
        step = max(1, len(body) // 6)
        for i in range(0, len(body), step):
            raw_chunks.append(body[i : i + step])
        if stats is not None:
            raw_chunks.append(
                f"\n[asm-llm-os] prefill: {stats.prefill_tok} tok in {stats.prefill_ms:.2f} ms ({stats.prefill_tps:.2f} tok/s)\n"
                f"[asm-llm-os] decode : {stats.decode_tok} tok in {stats.decode_ms:.2f} ms ({stats.decode_tps:.2f} tok/s, cores={stats.cores}) ctx={stats.ctx_used}/{stats.ctx_max}\n"
            )
        raw_chunks.append("\nasm-llm> ")

        accum = ""
        for part in raw_chunks:
            accum += part
            if self.chunk_delay > 0:
                time.sleep(self.chunk_delay)
            if on_chunk is not None:
                clean, _ = clean_serial_output(accum, line)
                on_chunk(clean)

        elapsed = time.monotonic() - start
        answer, parsed_stats = clean_serial_output(accum, line)
        return TurnResult(
            answer=answer,
            raw_text=accum,
            stats=parsed_stats or stats,
            elapsed_s=elapsed,
        )
