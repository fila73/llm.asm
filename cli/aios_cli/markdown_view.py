"""Markdown, `<think>` block, code block extraction, and Rich rendering."""

from __future__ import annotations

import re

from rich.console import Group, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .transport import TurnStats

_CLOSED_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL)


def split_think_and_answer(text: str) -> tuple[str, str, bool]:
    """Split Qwen3 `<think>...</think>` reasoning from the final answer.

    Handles unclosed `<think>...` during live streaming.

    Returns:
        `(think_text, answer_text, is_thinking)`
    """
    if not text:
        return "", "", False

    think_parts: list[str] = []
    pos = 0
    out_parts: list[str] = []
    is_thinking = False

    while pos < len(text):
        open_idx = text.find("<think>", pos)
        if open_idx == -1:
            out_parts.append(text[pos:])
            break

        out_parts.append(text[pos:open_idx])
        content_start = open_idx + len("<think>")
        close_idx = text.find("</think>", content_start)
        if close_idx == -1:
            think_parts.append(text[content_start:])
            is_thinking = True
            break

        think_parts.append(text[content_start:close_idx])
        pos = close_idx + len("</think>")

    think_text = "\n\n".join(part.strip() for part in think_parts if part.strip())
    answer_text = "".join(out_parts).strip()
    return think_text, answer_text, is_thinking


def extract_code_blocks(md_text: str) -> list[tuple[str, str]]:
    """Extract fenced ```lang ... ``` code blocks as `(lang, code)` tuples."""
    blocks: list[tuple[str, str]] = []
    for match in _CODE_BLOCK_RE.finditer(md_text):
        lang = match.group(1).strip()
        code = match.group(2)
        if code.endswith("\n"):
            code = code[:-1]
        blocks.append((lang, code))
    return blocks


def format_stats_footer(stats: TurnStats, elapsed_s: float | None = None) -> Text:
    """Format compact Rich metadata footer for a completed turn."""
    parts = [
        f"⚡ prefill {stats.prefill_tok} tok ({stats.prefill_tps:.2f} tok/s)",
        f"decode {stats.decode_tok} tok ({stats.decode_tps:.2f} tok/s)",
        f"cores={stats.cores}",
        f"ctx {stats.ctx_used}/{stats.ctx_max}",
    ]
    if elapsed_s is not None:
        parts.append(f"{elapsed_s:.2f}s")
    return Text(" · ".join(parts), style="dim cyan")


def render_turn_group(
    think_text: str,
    answer_text: str,
    is_thinking: bool,
    raw_mode: bool,
    stats: TurnStats | None,
    elapsed_s: float | None = None,
) -> Group:
    """Build a Rich `Group` for streaming or completed turn display."""
    renderables: list[RenderableType] = []

    if think_text:
        title = "💭 Thinking..." if is_thinking else "💭 Thinking"
        renderables.append(
            Panel(
                Text(think_text, style="dim italic"),
                title=title,
                title_align="left",
                border_style="dim magenta",
                padding=(0, 1),
            )
        )

    if answer_text:
        if raw_mode:
            renderables.append(Text(answer_text))
        else:
            renderables.append(Markdown(answer_text))
    elif stats is None:
        renderables.append(Text("⏳ Čekám na první token...", style="dim italic"))

    if stats is not None:
        renderables.append(format_stats_footer(stats, elapsed_s))

    return Group(*renderables)
