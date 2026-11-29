"""Markdown, `<think>` block, code block extraction, and Rich rendering."""

from __future__ import annotations

import re

from rich.console import Console, Group, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .emoji_utils import expand_shortcodes
from .transport import TurnStats

_CLOSED_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL)
_CLOSED_SHORTCODE_RE = re.compile(r":[a-z0-9_+-]+:")
_PARTIAL_SHORTCODE_RE = re.compile(r":[a-z0-9_+-]{0,24}$")
_CLOSED_TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
_UNCLOSED_TOOL_CALL_RE = re.compile(r"<tool_call>.*$", re.DOTALL)


def is_pure_tool_call_text(text: str) -> bool:
    """Return True if `text` is non-empty and consists solely of `<tool_call>` blocks."""
    if not text or not text.strip():
        return False
    stripped = _CLOSED_TOOL_CALL_RE.sub("", text)
    stripped = _UNCLOSED_TOOL_CALL_RE.sub("", stripped)
    return stripped.strip() == ""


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


def _partial_suffix_len(text: str, marker: str) -> int:
    """Return length of the longest non-empty strict prefix of `marker` at the end of `text`."""
    max_k = min(len(text), len(marker) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(marker[:k]):
            return k
    return 0


def _partial_backtick_hold(text: str, at_line_start: bool) -> int:
    """Return length of an incomplete line-start triple-backtick prefix at the end of `text`."""
    if at_line_start and text in {"`", "``"}:
        return len(text)
    if text.endswith("\n``"):
        return 2
    if text.endswith("\n`"):
        return 1
    return 0


def _partial_shortcode_suffix_len(text: str) -> int:
    """Return length of a trailing unclosed `:shortcode` candidate (up to 24 body chars)."""
    if ":" not in text:
        return 0
    last_end = 0
    for match in _CLOSED_SHORTCODE_RE.finditer(text):
        last_end = match.end()
    tail_match = _PARTIAL_SHORTCODE_RE.search(text, pos=last_end)
    if tail_match is None:
        return 0
    return len(text) - tail_match.start()


class AppendOnlyStreamRenderer:
    """Flicker-free append-only incremental stream renderer for terminal output."""

    def __init__(self, console: Console, raw_mode: bool = False) -> None:
        self._console = console
        self._raw_mode = raw_mode
        self._emitted_source = ""
        self._buf = ""
        self._state = "prose"
        self._in_think = False
        self._at_line_start = True
        self._waiting_shown = False
        self._emitted_any = False
        self._ends_with_newline = True

    def _reset(self) -> None:
        self._seen_len = 0
        self._buf = ""
        self._state = "prose"
        self._in_think = False
        self._at_line_start = True
        self._emitted_any = False
        self._ends_with_newline = True

    def _clear_waiting(self) -> None:
        if self._waiting_shown:
            self._waiting_shown = False
            stream = self._console.file
            stream.write("\r\x1b[2K")
            stream.flush()

    def _emit(self, s: str, style: str | None = None) -> None:
        if not s:
            return
        self._clear_waiting()
        self._console.print(
            Text(s, style=style or ""),
            end="",
            soft_wrap=True,
            markup=False,
            highlight=False,
        )
        self._console.file.flush()
        self._emitted_any = True
        self._ends_with_newline = s.endswith("\n")

    def _drain_prose(self, flush: bool) -> bool:
        """Process as much of `self._buf` in prose state as possible.

        Returns True to continue the outer drain loop, False to wait for more input.
        """
        think_idx = self._buf.find("<think>")
        fence_idx = -1
        if self._at_line_start and self._buf.startswith("```"):
            fence_idx = 0
        else:
            nl_fence = self._buf.find("\n```")
            if nl_fence != -1:
                fence_idx = nl_fence + 1

        if think_idx != -1 and (fence_idx == -1 or think_idx < fence_idx):
            prose_part = self._buf[:think_idx]
            if prose_part:
                self._emit(expand_shortcodes(prose_part), style=None)
            self._buf = self._buf[think_idx + len("<think>") :]
            self._at_line_start = False
            self._state = "think"
            if not self._in_think:
                self._in_think = True
                prefix = "\n" if (self._emitted_any and not self._ends_with_newline) else ""
                self._emit(f"{prefix}💭 Thinking:\n", style="dim magenta")
            return True

        if fence_idx != -1:
            prose_part = self._buf[:fence_idx]
            if prose_part:
                self._emit(expand_shortcodes(prose_part), style=None)
                self._at_line_start = prose_part.endswith("\n")
            self._buf = self._buf[fence_idx:]
            nl = self._buf.find("\n")
            if nl == -1:
                if not flush:
                    return False
                lang = self._buf[3:].rstrip("\r").strip()
                self._buf = ""
            else:
                lang = self._buf[3:nl].rstrip("\r").strip()
                self._buf = self._buf[nl + 1 :]
            prefix = "\n" if (self._emitted_any and not self._ends_with_newline) else ""
            self._emit(f"{prefix}─── {lang or 'code'} ───\n", style="dim cyan")
            self._state = "code"
            self._at_line_start = True
            return True

        if flush:
            if self._buf:
                self._emit(expand_shortcodes(self._buf), style=None)
                self._at_line_start = self._buf.endswith("\n")
                self._buf = ""
            return False

        hold = max(
            _partial_suffix_len(self._buf, "<think>"),
            _partial_backtick_hold(self._buf, self._at_line_start),
        )
        candidate = self._buf[:-hold] if hold else self._buf
        total_hold = hold + _partial_shortcode_suffix_len(candidate)
        flushable = self._buf[:-total_hold] if total_hold else self._buf
        if flushable:
            self._emit(expand_shortcodes(flushable), style=None)
            self._at_line_start = flushable.endswith("\n")
            self._buf = self._buf[len(flushable) :]
        return False

    def _drain_think(self, flush: bool) -> bool:
        """Process `self._buf` inside `<think>...</think>`."""
        close_idx = self._buf.find("</think>")
        if close_idx != -1:
            think_part = self._buf[:close_idx]
            if think_part:
                self._emit(think_part, style="dim italic")
            self._buf = self._buf[close_idx + len("</think>") :]
            if self._emitted_any and not self._ends_with_newline:
                self._emit("\n", style="dim italic")
            self._in_think = False
            self._state = "prose"
            self._at_line_start = True
            return True

        if flush:
            if self._buf:
                self._emit(self._buf, style="dim italic")
                self._buf = ""
            self._in_think = False
            self._state = "prose"
            self._at_line_start = self._ends_with_newline
            return False

        hold = _partial_suffix_len(self._buf, "</think>")
        flushable = self._buf[:-hold] if hold else self._buf
        if flushable:
            self._emit(flushable, style="dim italic")
            self._at_line_start = flushable.endswith("\n")
            self._buf = self._buf[len(flushable) :]
        return False

    def _drain_code(self, flush: bool) -> bool:
        """Process `self._buf` inside a fenced code block without shortcode expansion."""
        close_idx = -1
        if self._at_line_start and self._buf.startswith("```"):
            close_idx = 0
        else:
            nl_fence = self._buf.find("\n```")
            if nl_fence != -1:
                close_idx = nl_fence + 1

        if close_idx != -1:
            code_part = self._buf[:close_idx]
            if code_part:
                self._emit(code_part, style="cyan")
                self._at_line_start = code_part.endswith("\n")
            self._buf = self._buf[close_idx:]
            nl = self._buf.find("\n")
            if nl == -1:
                if not flush:
                    return False
                self._buf = ""
            else:
                self._buf = self._buf[nl + 1 :]
            if self._emitted_any and not self._ends_with_newline:
                self._emit("\n", style="cyan")
            self._emit("──────────────\n", style="dim cyan")
            self._state = "prose"
            self._at_line_start = True
            return True

        hold = 0 if flush else _partial_backtick_hold(self._buf, self._at_line_start)
        flushable = self._buf[:-hold] if hold else self._buf
        if flushable:
            self._emit(flushable, style="cyan")
            self._at_line_start = flushable.endswith("\n")
            self._buf = self._buf[len(flushable) :]

        if flush:
            if self._emitted_any and not self._ends_with_newline:
                self._emit("\n", style="cyan")
            self._emit("──────────────\n", style="dim cyan")
            self._state = "prose"
            self._at_line_start = True
        return False

    def _drain(self, flush: bool) -> None:
        while self._buf or flush:
            if self._state == "prose":
                keep_going = self._drain_prose(flush)
            elif self._state == "think":
                keep_going = self._drain_think(flush)
            else:
                keep_going = self._drain_code(flush)
            if not keep_going:
                break

    def feed(self, clean_so_far: str) -> None:
        """Feed cumulative clean text received from the serial stream (never re-emits)."""
        if not clean_so_far:
            if (
                not self._waiting_shown
                and not self._emitted_source
                and self._console.is_terminal
            ):
                self._console.print(
                    Text("⏳ Čekám na první token...", style="dim italic"),
                    end="",
                    soft_wrap=True,
                    markup=False,
                    highlight=False,
                )
                self._console.file.flush()
                self._waiting_shown = True
            return

        if clean_so_far.startswith(self._emitted_source):
            delta = clean_so_far[len(self._emitted_source) :]
            self._emitted_source = clean_so_far
        elif self._emitted_source.startswith(clean_so_far):
            # Ignore minor trailing trims once already streamed; never duplicate output.
            return
        else:
            # Find longest common prefix so we only append truly new trailing chars.
            common = 0
            limit = min(len(self._emitted_source), len(clean_so_far))
            while common < limit and self._emitted_source[common] == clean_so_far[common]:
                common += 1
            delta = clean_so_far[common:]
            self._emitted_source = clean_so_far

        if not delta:
            return

        if self._raw_mode:
            self._emit(delta, style=None)
            return

        self._buf += delta
        self._drain(flush=False)

    def finish(self, final_text: str) -> None:
        """Flush any buffered suffixes/blocks and end cleanly on a newline."""
        if final_text and len(final_text) >= len(self._emitted_source):
            self.feed(final_text)

        self._clear_waiting()
        if not self._raw_mode:
            self._drain(flush=True)

        if self._emitted_any and not self._ends_with_newline:
            self._emit("\n", style=None)
