"""Local tool-calling parser, primer, and sandboxed executor for `aios-cli`."""

from __future__ import annotations

import json
import os
import re
import shutil
import importlib.util
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .transport import SERIAL_MAX_BYTES

# Peer prompt budget: serial line limit minus headroom for wrappers/headers added by the CLI.
PEER_PROMPT_BYTES = SERIAL_MAX_BYTES - 512


@dataclass(slots=True)
class ToolSpec:
    """Metadata describing a local tool exposed to the bare-metal model."""

    name: str
    signature: str
    description: str
    mutating: bool


@dataclass(slots=True)
class ToolCall:
    """Parsed tool invocation emitted by the model."""

    name: str
    arguments: dict[str, Any]
    raw: str = ""


@dataclass(slots=True)
class ToolResult:
    """Result returned by executing a local tool call."""

    name: str
    ok: bool
    output: str
    truncated: bool = False


TOOL_SPECS: dict[str, ToolSpec] = {
    "read_file": ToolSpec(
        name="read_file",
        signature="read_file(path, start_line=None, end_line=None)",
        description="Read a UTF-8 text file (optionally 1-based line range).",
        mutating=False,
    ),
    "write_file": ToolSpec(
        name="write_file",
        signature="write_file(path, content, append=False)",
        description="Write or append UTF-8 text to a file (creates parent dirs).",
        mutating=True,
    ),
    "list_dir": ToolSpec(
        name="list_dir",
        signature='list_dir(path=".")',
        description="List files and subdirectories in a directory.",
        mutating=False,
    ),
    "search_text": ToolSpec(
        name="search_text",
        signature="search_text(path, pattern)",
        description="Count and show matching lines for a text/regex pattern in a file or directory.",
        mutating=False,
    ),
    "run_pytest": ToolSpec(
        name="run_pytest",
        signature='run_pytest(path=".")',
        description="Run pytest strictly inside scratch/.",
        mutating=False,
    ),
    "powershell": ToolSpec(
        name="powershell",
        signature="powershell(command, timeout=15)",
        description="Execute a PowerShell command in the working directory.",
        mutating=True,
    ),
    "ask_vm": ToolSpec(
        name="ask_vm",
        signature="ask_vm(target, prompt, files=None)",
        description="Query a peer AIOS VM (coder, chat, next, superman) for a sub-task (optional files list).",
        mutating=False,
    ),
    "ask_coder": ToolSpec(
        name="ask_coder",
        signature="ask_coder(prompt)",
        description="Shortcut for ask_vm('coder', prompt).",
        mutating=False,
    ),
}

_ARG_ALIASES: dict[str, str] = {
    "cmd": "command",
    "file_path": "path",
    "file": "path",
    "filepath": "path",
    "text": "content",
    "data": "content",
    "query": "pattern",
    "word": "pattern",
    "needle": "pattern",
    "keyword": "pattern",
    "vm": "target",
    "peer": "target",
    "question": "prompt",
    "task": "prompt",
    "message": "prompt",
    "paths": "files",
    "file_list": "files",
    "file_paths": "files",
}

_FENCE_BLOCK_RE = re.compile(
    r"```(?:tool_call|json)?[ \t]*\r?\n?(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


_SEARCH_SKIP_DIRS: frozenset[str] = frozenset({".git", ".venv", "__pycache__", "node_modules"})
_MAX_SEARCH_FILE_BYTES: int = 2 * 1024 * 1024
_MAX_SEARCH_PREVIEW_LINES: int = 25
_MAX_SEARCH_FILES: int = 5000
_MAX_SEARCH_SECONDS: float = 5.0
_MAX_READ_BYTES: int = _MAX_SEARCH_FILE_BYTES
_PYTEST_TIMEOUT_S: int = 15
_SEARCH_WORKER_GRACE_S: float = 2.0
_POST_KILL_GRACE_S: float = 2.0


_OUTPUT_CAP_BYTES: int = 1024 * 1024
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


def _create_kill_job() -> Any:
    """Create a Windows Job Object that kills its processes when closed (None on failure)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _BasicLimit(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")]

        class _ExtLimit(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimit),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _ExtLimit()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            k32.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


def _job_call(name: str, job: Any, *extra: Any) -> bool:
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = getattr(k32, name)
        fn.argtypes = [wintypes.HANDLE] + [type(e) if not isinstance(e, int) else wintypes.HANDLE
                                           for e in extra]
        if name == "TerminateJobObject":
            fn.argtypes = [wintypes.HANDLE, wintypes.UINT]
        return bool(fn(job, *extra))
    except Exception:
        return False


def _job_assign(job: Any, proc: subprocess.Popen) -> bool:
    return _job_call("AssignProcessToJobObject", job, int(proc._handle))  # type: ignore[attr-defined]


def _job_terminate(job: Any) -> None:
    _job_call("TerminateJobObject", job, 1)


def _job_close(job: Any) -> None:
    _job_call("CloseHandle", job)


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Kill `proc` and all of its descendants (best effort)."""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        else:
            import signal

            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def _read_tail(fh: Any, cap: int) -> str:
    """Read at most `cap` trailing bytes of temp file `fh` as text; mark truncation."""
    try:
        fh.flush()
        size = fh.seek(0, os.SEEK_END)
        start = max(0, size - cap)
        fh.seek(start)
        data = fh.read(cap)
    except Exception:
        return ""
    text = data.decode("utf-8", errors="replace")
    if start > 0:
        text = "[... výstup zkrácen ...]\n" + text
    return text


def run_bounded(
    argv: list[str],
    *,
    cwd: str | Path,
    timeout: float,
    env: dict[str, str] | None = None,
) -> tuple[int | None, str, str, bool]:
    """Run `argv` with a hard deadline; return (returncode, stdout, stderr, timed_out).

    Output goes to temporary files (never pipes), so descendants that inherit the
    handles cannot block the caller. On timeout the whole tree is killed (Job Object
    on Windows, process group elsewhere). Output is capped to the last 1 MiB each.
    """
    import tempfile

    kwargs: dict[str, Any] = {}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    job = _create_kill_job()
    out_f = tempfile.TemporaryFile()
    err_f = tempfile.TemporaryFile()
    timed_out = False
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out_f,
            stderr=err_f,
            shell=False,
            **kwargs,
        )
        in_job = bool(job) and _job_assign(job, proc)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        except BaseException:
            if in_job:
                _job_terminate(job)
            _kill_process_tree(proc)
            raise
        if timed_out:
            if in_job:
                _job_terminate(job)
            else:
                _kill_process_tree(proc)
            try:
                proc.wait(timeout=_POST_KILL_GRACE_S)
            except subprocess.TimeoutExpired:
                _kill_process_tree(proc)
        out = _read_tail(out_f, _OUTPUT_CAP_BYTES)
        err = _read_tail(err_f, _OUTPUT_CAP_BYTES)
        return proc.returncode, out, err, timed_out
    finally:
        if job:
            _job_close(job)  # KILL_ON_JOB_CLOSE reaps any surviving descendants
        for fh in (out_f, err_f):
            try:
                fh.close()
            except Exception:
                pass


def build_tool_primer(include_coop: bool = True) -> str:
    """Return a compact single-line tool primer without copyable placeholders."""
    coop_part = ", ask_vm(target,prompt) [coder|chat|next|superman]" if include_coop else ""
    return (
        "Local tools: read_file(path), write_file(path,content), list_dir(path), "
        f"search_text(path,pattern), run_pytest(path), powershell(command){coop_part}. "
        'Call: <tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call> '
        "then wait for <tool_response>."
    )


def truncate_utf8(
    text: str,
    max_bytes: int,
    suffix: str = " ...[truncated]",
) -> tuple[str, bool]:
    """Truncate `text` safely at a UTF-8 character boundary within `max_bytes`."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    if max_bytes <= 0:
        return "", True

    suffix_bytes = suffix.encode("utf-8")
    if len(suffix_bytes) >= max_bytes:
        budget = max_bytes
        use_suffix = ""
    else:
        budget = max_bytes - len(suffix_bytes)
        use_suffix = suffix

    cut = budget
    while cut > 0:
        try:
            prefix = encoded[:cut].decode("utf-8")
            return prefix + use_suffix, True
        except UnicodeDecodeError:
            cut -= 1
    return use_suffix, True


# Tool results cost prefill time on the guest (the limit is time, not memory), so the
# budget is per VM: small for the ctx-2048 VM, larger for the ctx-40960 ones.
TOOL_RESULT_BYTES_SMALL = 760
TOOL_RESULT_BYTES_DEFAULT = 2048
TOOL_RESULT_BYTES_MIN = 256
TOOL_RESULT_BYTES_MAX = 8192
# Room for `<tool_response>[name status] ` + `</tool_response>` around the result.
TOOL_LINE_OVERHEAD_BYTES = 140


def clamp_tool_result_bytes(value: int) -> int:
    """Clamp a requested tool-result budget to the supported range."""
    return max(TOOL_RESULT_BYTES_MIN, min(TOOL_RESULT_BYTES_MAX, int(value)))


def truncate_head_tail(text: str, max_bytes: int, head_ratio: float = 0.6) -> tuple[str, bool]:
    """Keep the head and the tail of `text` within `max_bytes` UTF-8 bytes.

    The dropped middle is replaced by ` ...[truncated N B]... `. Falls back to
    head-only truncation when the budget is too small for a useful tail.
    """
    encoded = text.encode("utf-8")
    total = len(encoded)
    if total <= max_bytes:
        return text, False
    if max_bytes <= 0:
        return "", True
    # Size the marker for the worst case (N = total), then fill in the real N.
    room = max_bytes - len(f" ...[truncated {total} B]... ".encode("utf-8"))
    if room < 32:
        return truncate_utf8(text, max_bytes)
    head_n = int(room * head_ratio)
    tail_n = room - head_n
    head = encoded[:head_n].decode("utf-8", errors="ignore")
    tail = encoded[total - tail_n :].decode("utf-8", errors="ignore")
    dropped = total - len(head.encode("utf-8")) - len(tail.encode("utf-8"))
    return f"{head} ...[truncated {dropped} B]... {tail}", True


_PYTEST_SUMMARY_RE = re.compile(
    r"^=*\s*(?:\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?)\b.*"
    r"|no tests ran) in [\d.]+s\b.*?=*$"
)
_PYTEST_BLOCK_RE = re.compile(r"^_{3,} .+ _{3,}$")
_PYTEST_SECTION_RE = re.compile(r"^={3,} .+ ={3,}$")


def summarize_pytest_output(text: str, max_bytes: int) -> tuple[str, bool]:
    """Reduce pytest output to the first failure block followed by the summary line.

    The summary line always survives and stays last. Without a recognisable summary
    line the output is only cut head+tail. Returns `(text, truncated)`.
    """
    lines = text.splitlines()
    summary_idx = next(
        (i for i in range(len(lines) - 1, -1, -1) if _PYTEST_SUMMARY_RE.match(lines[i].strip())),
        None,
    )
    if summary_idx is None:
        return truncate_head_tail(text, max_bytes)
    summary = lines[summary_idx].strip().strip("=").strip()
    blocks = [i for i in range(summary_idx) if _PYTEST_BLOCK_RE.match(lines[i].strip())]
    if not blocks:
        out, cut = truncate_head_tail(summary, max_bytes)
        return out, cut
    start = blocks[0]
    end = next(
        (
            i
            for i in range(start + 1, summary_idx)
            if _PYTEST_BLOCK_RE.match(lines[i].strip()) or _PYTEST_SECTION_RE.match(lines[i].strip())
        ),
        summary_idx,
    )
    body = "\n".join(lines[start:end]).strip()
    more = len(blocks) - 1
    tail = f"\n[+{more} more not shown]\n{summary}" if more else f"\n{summary}"
    body_budget = max_bytes - len(tail.encode("utf-8"))
    if body_budget < 32:
        out, _ = truncate_head_tail(summary, max_bytes)
        return out, True
    body_out, body_cut = truncate_head_tail(body, body_budget)
    return body_out + tail, body_cut or more > 0


def _normalize_arguments(args: dict[str, Any]) -> dict[str, Any]:
    """Normalize common LLM argument aliases into canonical parameter names."""
    normalized: dict[str, Any] = {}
    for key, value in args.items():
        canonical = _ARG_ALIASES.get(key, key)
        if canonical not in normalized or key == canonical:
            normalized[canonical] = value
    return normalized


def _extract_call_from_obj(
    obj: Any,
    allowed_names: set[str],
    raw: str,
    *,
    require_explicit_args: bool = False,
) -> ToolCall | None:
    """Validate and convert a decoded JSON object into a `ToolCall`."""
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or name not in allowed_names:
        return None

    raw_args: Any = None
    has_args_key = False
    for key in ("arguments", "args", "params"):
        if key in obj:
            raw_args = obj[key]
            has_args_key = True
            break

    if has_args_key:
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError:
                return None
    else:
        flat_args = {
            k: v
            for k, v in obj.items()
            if k not in {"name", "tool", "function", "arguments", "args", "params"}
        }
        if require_explicit_args and not flat_args:
            return None
        raw_args = flat_args
    if not isinstance(raw_args, dict):
        return None

    return ToolCall(name=name, arguments=_normalize_arguments(raw_args), raw=raw)


def parse_tool_calls(
    text: str,
    allowed_names: set[str] | None = None,
) -> list[ToolCall]:
    """Parse tool calls from model output using tagged, fenced, and bare JSON strategies."""
    if not text:
        return []

    allowed = allowed_names if allowed_names is not None else set(TOOL_SPECS.keys())
    decoder = json.JSONDecoder()

    # Primary: <tool_call> ... </tool_call> (or Qwen3 malformed '>' / EOF)
    calls: list[ToolCall] = []
    pos = 0
    while True:
        tag_idx = text.find("<tool_call>", pos)
        if tag_idx == -1:
            break
        cursor = tag_idx + len("<tool_call>")
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if text[cursor:].startswith("```"):
            nl = text.find("\n", cursor)
            if nl != -1:
                cursor = nl + 1
            else:
                cursor += 3
                if text[cursor:].lower().startswith("json"):
                    cursor += 4
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1

        try:
            obj, end_idx = decoder.raw_decode(text, cursor)
        except json.JSONDecodeError:
            pos = tag_idx + len("<tool_call>")
            continue

        tail_idx = end_idx
        close_tag = "</tool_call>"
        close_pos = text.find(close_tag, end_idx)
        if close_pos != -1 and text[end_idx:close_pos].strip("` \t\r\n") == "":
            tail_idx = close_pos + len(close_tag)
        else:
            gt_pos = text.find(">", end_idx)
            if gt_pos != -1 and text[end_idx:gt_pos].strip("` \t\r\n") == "":
                tail_idx = gt_pos + 1

        call = _extract_call_from_obj(
            obj,
            allowed,
            text[tag_idx:tail_idx],
            require_explicit_args=False,
        )
        if call is not None:
            calls.append(call)
        pos = tail_idx

    if calls:
        return calls

    # Fallback 1: fenced ```tool_call / ```json blocks
    for match in _FENCE_BLOCK_RE.finditer(text):
        block = match.group(1).strip()
        if not block:
            continue
        brace = block.find("{")
        if brace == -1:
            continue
        try:
            obj, _ = decoder.raw_decode(block, brace)
        except json.JSONDecodeError:
            continue
        call = _extract_call_from_obj(
            obj,
            allowed,
            match.group(0),
            require_explicit_args=True,
        )
        if call is not None:
            calls.append(call)

    if calls:
        return calls

    # Fallback 2: bare JSON objects with allowed "name" and dict arguments/args/params
    pos = 0
    while pos < len(text):
        brace = text.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            pos = brace + 1
            continue
        call = _extract_call_from_obj(
            obj,
            allowed,
            text[brace:end_idx],
            require_explicit_args=True,
        )
        if call is not None:
            calls.append(call)
            pos = end_idx
        else:
            pos = brace + 1

    return calls


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if value is None:
        return default
    return bool(value)


def _coerce_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


class PathRefused(ValueError):
    """Raised for paths the tools must never touch (UNC/device paths, NUL)."""


_NET_PATH_MSG = "síťové a device cesty nejsou povoleny"


def _check_raw_path(raw: str) -> None:
    """Reject UNC/device/NUL paths on the raw string, without any filesystem access."""
    s = raw.strip()
    if "\x00" in s:
        raise PathRefused("cesta obsahuje znak NUL")
    n = s.replace("/", "\\")
    if n.startswith("\\\\"):
        raise PathRefused(_NET_PATH_MSG)


def _refuse_paths(fn: Callable[..., "ToolResult"]) -> Callable[..., "ToolResult"]:
    """Turn `PathRefused` from a tool method into an error `ToolResult`."""
    import functools

    @functools.wraps(fn)
    def wrapper(self: "ToolExecutor", *args: Any, **kwargs: Any) -> "ToolResult":
        try:
            return fn(self, *args, **kwargs)
        except PathRefused as exc:
            return ToolResult(name=fn.__name__, ok=False, output=str(exc))

    return wrapper


def _read_capped_text(path: Path, cap: int | None = None) -> tuple[str, bool, int]:
    """Read at most `cap` bytes of `path`; return (text, capped, bytes_read)."""
    cap = _MAX_READ_BYTES if cap is None else cap
    with path.open("rb") as fh:
        data = fh.read(cap + 1)
    capped = len(data) > cap
    data = data[:cap]
    text = data.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text, capped, len(text.encode("utf-8"))


class ToolExecutor:
    """Execute local filesystem, PowerShell, and peer-VM tools within a configurable `cwd`."""

    def __init__(
        self,
        cwd: Path | None = None,
        max_result_bytes: int = TOOL_RESULT_BYTES_SMALL,
        peer_query_fn: Callable[[str, str], str] | None = None,
        scratch_root: Path | None = None,
        max_peer_prompt_bytes: int = PEER_PROMPT_BYTES,
        pytest_timeout: float = _PYTEST_TIMEOUT_S,
    ) -> None:
        self.cwd: Path = (cwd or Path.cwd()).resolve()
        self.scratch_root: Path = (scratch_root or (self.cwd / "scratch")).resolve()
        self.max_result_bytes = max_result_bytes
        self.peer_query_fn = peer_query_fn
        self.max_peer_prompt_bytes = max_peer_prompt_bytes
        self.pytest_timeout = pytest_timeout
        self.search_seconds = _MAX_SEARCH_SECONDS

    @property
    def model_line_bytes(self) -> int:
        """Byte budget of the whole `<tool_response>` line sent to the model."""
        return self.max_result_bytes + TOOL_LINE_OVERHEAD_BYTES

    def is_in_workspace(self, path: str | Path) -> bool:
        """Return True iff `path` resolves inside `self.cwd` or `self.scratch_root`."""
        raw = str(path).strip() if path is not None else ""
        if not raw:
            return False
        try:
            _check_raw_path(raw)
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = self.cwd / candidate
            resolved = candidate.resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        return resolved.is_relative_to(self.cwd) or resolved.is_relative_to(self.scratch_root)

    def needs_confirmation(self, call: ToolCall) -> bool:
        """Single policy: does `call` need explicit user approval (unless auto-approve)?"""
        args = _normalize_arguments(call.arguments)
        name = call.name
        if name in {"read_file", "list_dir", "search_text"}:
            raw = args.get("path")
            if name != "read_file" and (not isinstance(raw, str) or not raw.strip()):
                raw = "."
            if not isinstance(raw, str) or not raw.strip():
                return False  # executor will report the missing path
            if self._refused_path(raw):
                return False  # executor refuses it without any prompt
            return not self.is_in_workspace(raw)
        if name == "write_file":
            raw_w = str(args.get("path", "") or "")
            if self._refused_path(raw_w):
                return False
            return not self.is_in_scratch(raw_w)
        if name in {"run_pytest", "powershell"}:
            return True
        if name in {"ask_vm", "ask_coder"}:
            return False
        return True  # unknown tools: fail closed

    @staticmethod
    def _refused_path(raw: str) -> bool:
        try:
            _check_raw_path(raw)
        except PathRefused:
            return True
        return False

    def is_in_scratch(self, path: str | Path) -> bool:
        """Return True iff `path` resolves strictly inside `self.scratch_root`."""
        raw = str(path).strip() if path is not None else ""
        if not raw:
            return False
        try:
            _check_raw_path(raw)
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = self.cwd / candidate
            return candidate.resolve().is_relative_to(self.scratch_root)
        except (OSError, RuntimeError, ValueError):
            return False

    def resolve_path(self, path: str) -> Path:
        """Resolve `path` relative to `self.cwd` if not absolute."""
        if not isinstance(path, str) or not path.strip():
            raise ValueError("Missing required 'path' argument")
        _check_raw_path(path)
        candidate = Path(path.strip())
        if not candidate.is_absolute():
            candidate = self.cwd / candidate
        try:
            return candidate.resolve()
        except (OSError, RuntimeError) as exc:
            raise PathRefused(f"neplatná cesta: {exc}") from exc

    @_refuse_paths
    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> ToolResult:
        """Read a UTF-8 file (optionally sliced by 1-based line numbers)."""
        target = self.resolve_path(path)
        if not target.is_file():
            return ToolResult(name="read_file", ok=False, output=f"File not found: {target}")

        try:
            content, capped, byte_size = _read_capped_text(target)
        except OSError as exc:
            return ToolResult(name="read_file", ok=False, output=f"Error: {exc}")
        lines = content.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        start_idx = _coerce_optional_int(start_line)
        end_idx = _coerce_optional_int(end_line)

        if start_idx is not None or end_idx is not None:
            s = max(1, start_idx if start_idx is not None else 1)
            e = end_idx if end_idx is not None else len(lines)
            if e < s:
                selected: list[str] = []
            else:
                selected = [
                    f"{line_no}: {line}"
                    for line_no, line in enumerate(lines[s - 1 : e], start=s)
                ]
            body = "\n".join(selected)
        else:
            body = content

        cap_note = f" truncated>{_MAX_READ_BYTES}" if capped else ""
        header = f"[file={target.name} lines={len(lines)} bytes={byte_size}{cap_note}]"
        payload = f"{header}\n{body}" if body else header
        out, truncated = truncate_head_tail(payload, self.max_result_bytes)
        return ToolResult(name="read_file", ok=True, output=out, truncated=truncated or capped)

    @_refuse_paths
    def write_file(
        self,
        path: str,
        content: str,
        append: bool = False,
    ) -> ToolResult:
        """Write or append UTF-8 `content` to `path`, creating parent directories."""
        target = self.resolve_path(path)
        if content is None:
            raise ValueError("Missing required 'content' argument")
        text = str(content)
        target.parent.mkdir(parents=True, exist_ok=True)
        byte_count = len(text.encode("utf-8"))

        if _coerce_bool(append, default=False):
            with target.open("a", encoding="utf-8") as fh:
                fh.write(text)
        else:
            target.write_text(text, encoding="utf-8")

        return ToolResult(
            name="write_file",
            ok=True,
            output=f"Wrote {byte_count} bytes to {target}",
        )

    @_refuse_paths
    def list_dir(self, path: str | None = ".") -> ToolResult:
        """List sorted directory entries (`name/` for dirs, `name (N B)` for files)."""
        dir_arg = path if isinstance(path, str) and path.strip() else "."
        target = self.resolve_path(dir_arg)
        if not target.is_dir():
            return ToolResult(
                name="list_dir",
                ok=False,
                output=f"Directory not found: {target}",
            )

        entries = sorted(target.iterdir(), key=lambda p: p.name.lower())
        if not entries:
            return ToolResult(name="list_dir", ok=True, output="(empty directory)")

        formatted: list[str] = []
        for entry in entries:
            if entry.is_dir():
                formatted.append(f"{entry.name}/")
            else:
                size = entry.stat().st_size
                formatted.append(f"{entry.name} ({size} B)")

        out, truncated = truncate_head_tail("\n".join(formatted), self.max_result_bytes)
        return ToolResult(name="list_dir", ok=True, output=out, truncated=truncated)

    @_refuse_paths
    def search_text(self, path: str, pattern: str) -> ToolResult:
        """Count and preview lines matching `pattern` in a file or directory."""
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError("Missing required 'pattern' argument")

        path_arg = path if isinstance(path, str) and path.strip() else "."
        target = self.resolve_path(path_arg)
        if not target.exists():
            return ToolResult(
                name="search_text",
                ok=False,
                output=f"Path not found: {target}",
            )

        import tempfile

        cfg = {
            "target": str(target),
            "pattern": pattern,
            "max_files": _MAX_SEARCH_FILES,
            "max_file_bytes": _MAX_SEARCH_FILE_BYTES,
            "max_preview": _MAX_SEARCH_PREVIEW_LINES,
            "seconds": self.search_seconds,
            "skip_dirs": sorted(_SEARCH_SKIP_DIRS),
        }
        pkg_parent = Path(__file__).resolve().parent.parent
        env = os.environ.copy()
        old_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_parent}{os.pathsep}{old_pp}" if old_pp else str(pkg_parent)
        fd, cfg_name = tempfile.mkstemp(prefix="aios_search_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh)
            returncode, stdout, stderr, timed_out = run_bounded(
                [sys.executable, "-m", "aios_cli.search_worker", cfg_name],
                cwd=pkg_parent,
                env=env,
                timeout=self.search_seconds + _SEARCH_WORKER_GRACE_S,
            )
        finally:
            try:
                os.unlink(cfg_name)
            except OSError:
                pass
        if timed_out:
            return ToolResult(
                name="search_text",
                ok=False,
                output="hledání překročilo časový limit",
            )
        try:
            data = json.loads(stdout)
        except ValueError:
            return ToolResult(
                name="search_text",
                ok=False,
                output=f"hledání selhalo (exit {returncode}): {stderr.strip()[-200:]}",
            )
        if data.get("status") == "refused":
            return ToolResult(name="search_text", ok=False, output="cesta je odkaz (symlink/junction)")
        if data.get("status") != "ok":
            return ToolResult(
                name="search_text",
                ok=False,
                output=f"Path not found: {target}",
            )

        previews: list[str] = data["previews"]
        stopped_early: str = data.get("stopped_early", "")
        header = (
            f"[search path={target.name} pattern={pattern!r} "
            f"matches={data['total']} lines={data['lines']} files={data['files']}]"
        )
        body = "\n".join(previews) if previews else "(no matches)"
        if stopped_early:
            header += f"\n[hledání předčasně ukončeno: {stopped_early}; výsledky jsou neúplné]"
        out, truncated = truncate_head_tail(f"{header}\n{body}", self.max_result_bytes)
        return ToolResult(name="search_text", ok=True, output=out, truncated=truncated)

    def powershell(self, command: str, timeout: int = 15) -> ToolResult:
        """Run a non-interactive PowerShell command in `self.cwd`."""
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Missing required 'command' argument")

        exe = shutil.which("pwsh") or shutil.which("powershell")
        if exe is None:
            return ToolResult(
                name="powershell",
                ok=False,
                output="PowerShell executable ('pwsh' or 'powershell') not found",
            )

        timeout_val = _coerce_optional_int(timeout)
        clamped = max(1, min(60, timeout_val if timeout_val is not None else 15))
        wrapped = (
            "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); "
            f"$OutputEncoding = [Console]::OutputEncoding; {command}"
        )

        returncode, stdout, stderr, timed_out = run_bounded(
            [exe, "-NoProfile", "-NonInteractive", "-Command", wrapped],
            cwd=self.cwd,
            timeout=clamped,
        )
        if timed_out:
            return ToolResult(
                name="powershell",
                ok=False,
                output=f"Command timed out after {clamped}s",
            )

        summary = f"exit_code={returncode} | stdout={stdout.strip()} | stderr={stderr.strip()}"
        out, truncated = truncate_head_tail(summary, self.max_result_bytes)
        return ToolResult(
            name="powershell",
            ok=returncode == 0,
            output=out,
            truncated=truncated,
        )

    def pytest_target(self, path: str | None = ".") -> Path:
        """Return the path `run_pytest(path)` would actually run (raises PathRefused)."""
        raw = path.strip() if isinstance(path, str) else ""
        if not raw or raw == ".":
            return self.scratch_root
        candidate = Path(raw)
        target = self.resolve_path(raw)
        if not target.is_relative_to(self.scratch_root) and not candidate.is_absolute():
            alt = (self.scratch_root / candidate).resolve()
            if alt.is_relative_to(self.scratch_root) and alt.exists():
                target = alt
        return target

    @_refuse_paths
    def run_pytest(self, path: str | None = ".") -> ToolResult:
        """Run pytest strictly inside `self.scratch_root`."""
        target = self.pytest_target(path)

        if not target.is_relative_to(self.scratch_root):
            return ToolResult(
                name="run_pytest",
                ok=False,
                output=f"Refused: pytest path must be strictly inside {self.scratch_root}",
            )

        if not target.exists():
            return ToolResult(
                name="run_pytest",
                ok=False,
                output=f"Path not found: {target}",
            )

        if importlib.util.find_spec("pytest") is None:
            return ToolResult(
                name="run_pytest",
                ok=False,
                output="pytest není nainstalován (pip install pytest)",
            )

        run_cwd = target if target.is_dir() else target.parent
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{run_cwd}{os.pathsep}{existing_pp}" if existing_pp else str(run_cwd)

        returncode, stdout, stderr, timed_out = run_bounded(
            [sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", str(target)],
            cwd=run_cwd,
            env=env,
            timeout=self.pytest_timeout,
        )
        if timed_out:
            return ToolResult(
                name="run_pytest",
                ok=False,
                output=f"pytest timed out after {self.pytest_timeout:g}s",
            )

        parts = [part for part in (stdout.strip(), stderr.strip()) if part]
        combined = "\n".join(parts) if parts else f"exit_code={returncode}"
        out, truncated = summarize_pytest_output(combined, self.max_result_bytes)
        return ToolResult(
            name="run_pytest",
            ok=returncode == 0,
            output=out,
            truncated=truncated,
        )

    def _resolve_peer_file(self, raw_path: str) -> tuple[Path | None, str | None]:
        """Resolve a file path strictly inside `cwd` or `scratch_root` for peer delegation."""
        spec = raw_path.strip()
        if not spec:
            return None, "Empty file path"
        candidate = Path(spec)
        resolved = self.resolve_path(spec)
        in_allowed = resolved.is_relative_to(self.cwd) or resolved.is_relative_to(self.scratch_root)
        if (not in_allowed or not resolved.is_file()) and not candidate.is_absolute():
            alt = (self.scratch_root / candidate).resolve()
            if alt.is_relative_to(self.scratch_root) and alt.is_file():
                resolved = alt
                in_allowed = True
        if not in_allowed:
            return None, f"Refused: file path '{spec}' is outside workspace and scratch/"
        if not resolved.is_file():
            return None, f"File not found: {spec}"
        return resolved, None

    @_refuse_paths
    def ask_vm(
        self,
        target: str,
        prompt: str,
        files: list[str] | tuple[str, ...] | str | None = None,
    ) -> ToolResult:
        """Ask a peer AIOS VM (`target`) a sub-question via `peer_query_fn`."""
        if not isinstance(target, str) or not target.strip():
            raise ValueError("Missing required 'target' argument")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Missing required 'prompt' argument")
        if self.peer_query_fn is None:
            return ToolResult(
                name="ask_vm",
                ok=False,
                output="Peer VM cooperation is disabled or unavailable",
            )

        file_specs: list[str] = []
        if isinstance(files, str):
            file_specs = [part.strip() for part in files.split(",") if part.strip()]
        elif isinstance(files, (list, tuple)):
            file_specs = [str(part).strip() for part in files if str(part).strip()]
        elif files is not None:
            return ToolResult(
                name="ask_vm",
                ok=False,
                output="Invalid 'files' argument: expected list of paths or string",
            )

        file_blocks: list[str] = []
        for spec in file_specs:
            resolved, err = self._resolve_peer_file(spec)
            if err is not None or resolved is None:
                return ToolResult(name="ask_vm", ok=False, output=err or f"Invalid file: {spec}")
            if resolved.is_relative_to(self.cwd):
                display_path = resolved.relative_to(self.cwd).as_posix()
            elif resolved.is_relative_to(self.scratch_root):
                display_path = f"scratch/{resolved.relative_to(self.scratch_root).as_posix()}"
            else:
                display_path = resolved.name
            content, _cap, _n = _read_capped_text(resolved)
            file_blocks.append(f"[file: {display_path}]\n{content}\n[/file]")

        clean_prompt = prompt.strip()
        if file_blocks:
            files_text = "\n".join(file_blocks)
            prompt_suffix = f"\n\n{clean_prompt}"
            prompt_bytes = len(prompt_suffix.encode("utf-8"))
            files_budget = max(0, self.max_peer_prompt_bytes - prompt_bytes)
            if files_budget > 0:
                capped_files, _ = truncate_utf8(files_text, files_budget)
                combined_prompt = f"{capped_files}{prompt_suffix}"
            else:
                combined_prompt, _ = truncate_utf8(clean_prompt, self.max_peer_prompt_bytes)
        else:
            combined_prompt = clean_prompt

        reply = self.peer_query_fn(target.strip(), combined_prompt)
        out, truncated = truncate_head_tail(str(reply), self.max_result_bytes)
        return ToolResult(name="ask_vm", ok=True, output=out, truncated=truncated)

    def ask_coder(self, prompt: str) -> ToolResult:
        """Shortcut for `ask_vm('coder', prompt)`."""
        res = self.ask_vm(target="coder", prompt=prompt)
        return ToolResult(
            name="ask_coder",
            ok=res.ok,
            output=res.output,
            truncated=res.truncated,
        )

    def execute(self, call: ToolCall) -> ToolResult:
        """Dispatch a `ToolCall`, catching all exceptions into a `ToolResult`."""
        args = _normalize_arguments(call.arguments)
        try:
            if call.name == "read_file":
                return self.read_file(
                    path=args.get("path", ""),
                    start_line=args.get("start_line"),
                    end_line=args.get("end_line"),
                )
            if call.name == "write_file":
                return self.write_file(
                    path=args.get("path", ""),
                    content=args.get("content"),
                    append=args.get("append", False),
                )
            if call.name == "list_dir":
                return self.list_dir(path=args.get("path", "."))
            if call.name == "search_text":
                return self.search_text(
                    path=args.get("path", "."),
                    pattern=args.get("pattern", ""),
                )
            if call.name == "run_pytest":
                return self.run_pytest(path=args.get("path", "."))
            if call.name == "powershell":
                return self.powershell(
                    command=args.get("command", ""),
                    timeout=args.get("timeout", 15),
                )
            if call.name == "ask_vm":
                return self.ask_vm(
                    target=args.get("target", ""),
                    prompt=args.get("prompt", ""),
                    files=args.get("files"),
                )
            if call.name == "ask_coder":
                return self.ask_coder(prompt=args.get("prompt", ""))
            return ToolResult(
                name=call.name,
                ok=False,
                output=f"Unknown tool: {call.name}",
            )
        except Exception as exc:
            return ToolResult(name=call.name, ok=False, output=f"Error: {exc}")


def format_tool_result_for_model(
    result: ToolResult,
    max_bytes: int = TOOL_RESULT_BYTES_SMALL + TOOL_LINE_OVERHEAD_BYTES,
) -> str:
    """Format a `ToolResult` as a single `<tool_response>` line <= `max_bytes` UTF-8 bytes."""
    normalized = (
        result.output.replace("\r\n", " | ")
        .replace("\r", " | ")
        .replace("\n", " | ")
    )
    cleaned = "".join(ch for ch in normalized if ord(ch) >= 0x20 and ord(ch) != 0x7F)
    status = "ok" if result.ok else "error"
    prefix = f"<tool_response>[{result.name} {status}] "
    close_tag = "</tool_response>"
    budget = max(0, max_bytes - len(prefix.encode("utf-8")) - len(close_tag.encode("utf-8")))
    body, _ = truncate_head_tail(cleaned, budget)
    return prefix + body + close_tag
