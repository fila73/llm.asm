"""Multi-round agentic workflow helpers: task hints, sanity checks, and retries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .markdown_view import split_think_and_answer
from .tools import ToolCall, ToolResult, truncate_utf8

_FILENAME_RE = re.compile(
    r"\b([\w./-]+\.(?:txt|md|py|json|ps1|sh|asm|c|h|csv|log|yml|yaml|toml))\b",
    re.IGNORECASE,
)

_INTENT_RULES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        (
            "kolikrát",
            "kolikrat",
            "vyskytuje",
            "najdi",
            "vyhledej",
            "hledej",
            "search",
            "grep",
            "occurrences",
            "how many times",
            "count of",
        ),
        "search_text",
        "Hint: use search_text(path,pattern) or powershell.",
    ),
    (
        (
            "kolik řádk",
            "kolik radk",
            "počet řádk",
            "pocet radk",
            "how many lines",
            "line count",
        ),
        "read_file",
        "Hint: use powershell or read_file(path).",
    ),
    (
        (
            "vytvoř",
            "vytvor",
            "zapiš",
            "zapis",
            "ulož",
            "uloz",
            "create file",
            "write to",
        ),
        "write_file",
        "Hint: use write_file(path,content) and put the actual requested text inside content.",
    ),
    (
        (
            "vypiš soubor",
            "vypis soubor",
            "jaké soubory",
            "jake soubory",
            "seznam soubor",
            "list files",
            "adresář",
            "adresar",
            "directory",
        ),
        "list_dir",
        "Hint: use list_dir(path).",
    ),
    (
        (
            "powershell",
            "spusť",
            "spust",
            "příkaz",
            "prikaz",
            "run command",
            "execute",
        ),
        "powershell",
        "Hint: use powershell(command).",
    ),
    (
        (
            "ask_vm",
            "ask_coder",
            "ask coder",
            "ask next",
            "ask superman",
            "ask chat",
            "zeptej se coder",
            "zeptej se next",
            "zeptej se superman",
            "zeptej se chat",
            "delegate to",
            "deleguj",
            "poraď se s coder",
            "porad se s coder",
        ),
        "ask_vm",
        "Hint: use ask_vm(target,prompt) with target coder, chat, next, or superman.",
    ),
)


@dataclass(slots=True)
class TaskHints:
    """Heuristics derived from the user prompt and local working directory."""

    needs_tool: bool
    referenced_files: list[str]
    suggested_tool_hint: str
    target_tool: str = ""
    target_file: str = ""


def detect_task_hints(
    prompt: str,
    cwd: Path,
    coop_enabled: bool = True,
) -> TaskHints:
    """Detect whether `prompt` needs local tools and extract referenced local entries."""
    lower_prompt = prompt.lower()
    referenced_files: list[str] = []

    if cwd.is_dir():
        try:
            entries = sorted(cwd.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            entries = []
        for entry in entries:
            if entry.name == ".git":
                continue
            if entry.name.lower() in lower_prompt:
                referenced_files.append(entry.name)

    extracted_files = [m.group(1) for m in _FILENAME_RE.finditer(prompt)]
    target_file = referenced_files[0] if referenced_files else (extracted_files[0] if extracted_files else "")

    for keywords, tool_name, hint in _INTENT_RULES:
        if tool_name == "ask_vm" and not coop_enabled:
            continue
        if any(kw in lower_prompt for kw in keywords):
            return TaskHints(
                needs_tool=True,
                referenced_files=referenced_files,
                suggested_tool_hint=hint,
                target_tool=tool_name,
                target_file=target_file,
            )

    if referenced_files:
        return TaskHints(
            needs_tool=True,
            referenced_files=referenced_files,
            suggested_tool_hint="Hint: use read_file(path) or search_text(path,pattern).",
            target_tool="read_file",
            target_file=target_file,
        )

    return TaskHints(
        needs_tool=False,
        referenced_files=[],
        suggested_tool_hint="",
        target_tool="",
        target_file="",
    )


def deterministic_sanity_check(
    prompt: str,
    answer: str,
    tool_history: list[tuple[ToolCall, ToolResult]],
    hints: TaskHints,
    sent_prompt: str = "",
) -> tuple[bool, str]:
    """Run fast deterministic checks on candidate answer and tool execution history."""
    if "<tool_response" in answer or "TOOL_RESULT (" in answer:
        return False, "fabricated tool output"
    if "<tool_call" in answer:
        return False, "unexecuted tool_call in answer"
    if hints.needs_tool and not tool_history:
        return False, "missing required tool call"
    stripped = answer.strip()
    if not stripped:
        return False, "empty answer"
    norm_ans = stripped.rstrip("?!.").lower()
    if norm_ans == prompt.strip().rstrip("?!.").lower():
        return False, "echoed user question"
    if sent_prompt and norm_ans == sent_prompt.strip().rstrip("?!.").lower():
        return False, "echoed prompt"
    if stripped.startswith(("Retry ", "Correction (")):
        return False, "echoed prompt"
    if (
        tool_history
        and not tool_history[-1][1].ok
        and "missing required" in tool_history[-1][1].output.lower()
    ):
        return False, f"tool error: {tool_history[-1][1].output}"
    return True, "ok"


def _normalize_single_line(text: str) -> str:
    cleaned = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return " ".join(cleaned.split())


def build_llm_sanity_prompt(
    user_prompt: str,
    last_tool_summary: str,
    candidate_answer: str,
) -> str:
    """Build a compact <= 600B sanity-check prompt verifying answer vs tool output."""
    u, _ = truncate_utf8(_normalize_single_line(user_prompt), 120, suffix="...")
    t, _ = truncate_utf8(_normalize_single_line(last_tool_summary), 180, suffix="...")
    a, _ = truncate_utf8(_normalize_single_line(candidate_answer), 140, suffix="...")
    prompt = (
        f'Sanity check: User asked "{u}". Tool returned "{t}". '
        f'Answer was "{a}". Does the answer accurately match the tool result? '
        "Reply ONLY: OK or RETRY: <short reason>."
    )
    if len(prompt.encode("utf-8")) > 600:
        prompt, _ = truncate_utf8(prompt, 600, suffix="")
    return prompt


def parse_llm_sanity_verdict(reply: str) -> tuple[bool, str]:
    """Parse LLM sanity-check verdict (`OK` or `RETRY: <reason>`)."""
    answer = split_think_and_answer(reply)[1]
    cleaned = answer.strip()
    if cleaned.upper().startswith("RETRY"):
        if ":" in cleaned:
            reason = cleaned.split(":", 1)[1].strip()
        else:
            reason = cleaned[5:].strip(" -")
        return False, reason or "sanity check requested retry"
    return True, "OK"


def build_retry_prompt(
    user_prompt: str,
    failure_reason: str,
    hints: TaskHints,
    attempt: int,
    previous_answer: str = "",
) -> str:
    """Build a direct imperative retry prompt that Qwen3-0.6B won't echo verbatim."""
    clean_user = _normalize_single_line(user_prompt)
    clean_reason = _normalize_single_line(failure_reason)

    if failure_reason == "missing required tool call":
        if hints.target_tool == "write_file" and previous_answer.strip():
            if hints.target_file:
                return (
                    f"Save the text above to {hints.target_file} now. "
                    f'Output ONLY a JSON <tool_call> for write_file with "path": "{hints.target_file}" '
                    'and "content" containing the text.'
                )
            return (
                "Save the text above to the file now. "
                'Output ONLY a JSON <tool_call> for write_file with "path" and "content".'
            )
        if hints.target_tool == "search_text":
            return f"Call search_text now using <tool_call> with path and pattern for: {clean_user}"
        if hints.target_tool == "read_file":
            return f"Call read_file now using <tool_call> with path for: {clean_user}"
        if hints.target_tool == "list_dir":
            return f'Call list_dir now using <tool_call> with path "." for: {clean_user}'
        if hints.target_tool == "powershell":
            return f"Call powershell now using <tool_call> with command for: {clean_user}"
        if hints.target_tool == "ask_vm":
            return f"Call ask_vm now using <tool_call> with target and prompt for: {clean_user}"

    hint_part = f"{hints.suggested_tool_hint} " if hints.suggested_tool_hint else ""
    return (
        f"Correction ({clean_reason}): {hint_part}"
        f"Output ONLY the corrected <tool_call> or final answer for: {clean_user}"
    ).strip()
