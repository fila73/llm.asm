"""Multi-round agentic workflow helpers: task hints, sanity checks, and retries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .markdown_view import split_think_and_answer
from .tools import ToolCall, ToolResult, truncate_utf8

_INTENT_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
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
        "Hint: use powershell or read_file(path).",
    ),
    (
        (
            "vytvoř",
            "vytvor",
            "zapiš",
            "zapis",
            "ulož do souboru",
            "create file",
            "write to",
        ),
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
        "Hint: use powershell(command).",
    ),
)


@dataclass(slots=True)
class TaskHints:
    """Heuristics derived from the user prompt and local working directory."""

    needs_tool: bool
    referenced_files: list[str]
    suggested_tool_hint: str


def detect_task_hints(prompt: str, cwd: Path) -> TaskHints:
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

    for keywords, hint in _INTENT_RULES:
        if any(kw in lower_prompt for kw in keywords):
            return TaskHints(
                needs_tool=True,
                referenced_files=referenced_files,
                suggested_tool_hint=hint,
            )

    if referenced_files:
        return TaskHints(
            needs_tool=True,
            referenced_files=referenced_files,
            suggested_tool_hint="Hint: use read_file(path) or search_text(path,pattern).",
        )

    return TaskHints(
        needs_tool=False,
        referenced_files=[],
        suggested_tool_hint="",
    )


def deterministic_sanity_check(
    prompt: str,
    answer: str,
    tool_history: list[tuple[ToolCall, ToolResult]],
    hints: TaskHints,
) -> tuple[bool, str]:
    """Run fast deterministic checks on candidate answer and tool execution history."""
    if "<tool_response" in answer or "TOOL_RESULT (" in answer:
        return False, "fabricated tool output"
    if "<tool_call" in answer:
        return False, "unexecuted tool_call in answer"
    if hints.needs_tool and not tool_history:
        return False, "missing required tool call"
    if not answer.strip():
        return False, "empty answer"
    if (
        answer.strip().rstrip("?!.").lower()
        == prompt.strip().rstrip("?!.").lower()
    ):
        return False, "echoed user question"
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
) -> str:
    """Build a compact single-line retry prompt with failure feedback and tool hint."""
    clean_user = _normalize_single_line(user_prompt)
    clean_reason = _normalize_single_line(failure_reason)
    if hints.suggested_tool_hint:
        return (
            f"Retry {attempt}: Previous attempt failed ({clean_reason}). "
            f"{hints.suggested_tool_hint} Original task: {clean_user}"
        ).strip()
    return (
        f"Retry {attempt}: Previous attempt failed ({clean_reason}). "
        f"Original task: {clean_user}"
    ).strip()
