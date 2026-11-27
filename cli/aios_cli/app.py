"""Interactive REPL, key bindings, completions, and local/remote commands."""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

from prompt_toolkit import PromptSession
from prompt_toolkit.application.current import get_app_or_none
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .emoji_utils import EMOJI_MAP, expand_shortcodes, search_emojis
from .markdown_view import (
    AppendOnlyStreamRenderer,
    extract_code_blocks,
    format_stats_footer,
    render_turn_group,
    split_think_and_answer,
)
from .tools import (
    TOOL_SPECS,
    ToolCall,
    ToolExecutor,
    ToolResult,
    build_tool_primer,
    format_tool_result_for_model,
    parse_tool_calls,
)
from .transport import (
    BareMetalSerialTransport,
    SerialTransport,
    TurnResult,
    TurnStats,
    prepare_serial_line,
)
from .workflow import (
    build_llm_sanity_prompt,
    build_retry_prompt,
    detect_task_hints,
    deterministic_sanity_check,
    parse_llm_sanity_verdict,
)

LOCAL_COMMANDS: dict[str, str] = {
    "/copy": "Zkopíruje nebo uloží odpověď / code bloky (/copy [code [n|all|*] [soubor]])",
    "/render": "Vykreslí poslední odpověď v Rich Markdownu (/render [on|off] přepíná auto-render)",
    "/save": "Uloží celou konverzaci jako Markdown (/save [soubor.md])",
    "/export": "Uloží JSON přepis konverzace (/export [soubor.json])",
    "/file": "Načte lokální soubor jako prompt (/file <cesta>)",
    "/tools": "Ovládání lokálních nástrojů (/tools [on|off|auto|ask|list])",
    "/workflow": "Ovládání multi-round workflow (/workflow [on|fast|off|status])",
    "/cwd": "Zobrazí nebo změní pracovní adresář nástrojů (/cwd [cesta])",
    "/ps": "Spustí PowerShell (/ps <cmd>, /ps! <cmd> pošle výsledek modelu)",
    "/read": "Načte a zobrazí lokální soubor v panelu (/read <cesta>)",
    "/raw": "Přepne Markdown / RAW zobrazení",
    "/retry": "Znovu odešle poslední prompt",
    "/status": "Zobrazí stav VM, kontext a latenci",
    "/emoji": "Vyhledá emoji shortcody (/emoji [dotaz])",
    "/history": "Zobrazí nedávné prompty",
    "/multiline": "Přepne Enter=odeslat vs Enter=nový řádek (Alt+Enter=odeslat)",
    "/font": "Nainstaluje / nastaví font Obel Mono",
    "/exit": "Ukončí CLI (bez vypnutí VM)",
    "/quit": "Ukončí CLI (bez vypnutí VM)",
}

REMOTE_COMMANDS: dict[str, str] = {
    "/temp": "Teplota vzorkování (/temp [0.0..2.0], 0=deterministický)",
    "/topp": "Top-p práh (/topp [0.01..1.0], výchozí 0.95)",
    "/seed": "RNG seed pro vzorkování (/seed [číslo|random])",
    "/bench": "Spustí vestavěný benchmark na bare-metal OS",
    "/think": "Zapne Qwen3 <think> uvažování",
    "/nothink": "Vypne <think> (přímá odpověď)",
    "/clear": "Vymaže KV-cache konverzaci v OS",
    "/help": "Zobrazí přehled lokálních i vzdálených příkazů",
    "/halt": "Vypne bare-metal VM (vyžaduje potvrzení y)",
}

ALL_COMMANDS: dict[str, str] = {**LOCAL_COMMANDS, **REMOTE_COMMANDS}
_REMOTE_OS_COMMANDS: set[str] = {
    "/temp",
    "/topp",
    "/seed",
    "/bench",
    "/think",
    "/nothink",
    "/clear",
    "/new",
    "/reset",
    "/halt",
    "/help",
}

_SAMPLING_MODE_RE = re.compile(r"\[mode\]\s+temp=([0-9.]+)\s+topp=([0-9.]+)\s+seed=(\d+)")

VM_DEFAULTS: dict[int, tuple[str, int]] = {
    250: ("Qwen3-0.6B Q8_0", 2048),
    252: ("Qwen3-30B-A3B MoE Q4_0", 40960),
}

_EMOJI_TOKEN_RE = re.compile(r":([a-z0-9_+-]*)$")


def configure_utf8_console() -> None:
    """Ensure stdout/stderr use UTF-8 on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_key_bindings(submit_with_enter_ref: list[bool]) -> KeyBindings:
    """Build multiline-friendly prompt_toolkit KeyBindings for Windows & VT100."""
    kb = KeyBindings()

    @kb.add("up")
    def _up(event: KeyPressEvent) -> None:
        event.current_buffer.auto_up()

    @kb.add("down")
    def _down(event: KeyPressEvent) -> None:
        event.current_buffer.auto_down()

    def _insert_newline(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    # Windows Terminal CSI-u Shift+Enter: \x1b[13;2u
    kb.add("escape", "[", "1", "3", ";", "2", "u")(_insert_newline)
    # xterm modifyOtherKeys Shift+Enter: \x1b[27;2;13~
    kb.add("escape", "[", "2", "7", ";", "2", ";", "1", "3", "~")(_insert_newline)
    # Ctrl+J
    kb.add("c-j")(_insert_newline)

    @kb.add("escape", "enter")
    def _alt_enter(event: KeyPressEvent) -> None:
        if submit_with_enter_ref[0]:
            event.current_buffer.insert_text("\n")
        else:
            event.current_buffer.validate_and_handle()

    @kb.add("enter")
    def _enter(event: KeyPressEvent) -> None:
        if event.key_sequence and event.key_sequence[0].data == "\x1b[27;2;13~":
            event.current_buffer.insert_text("\n")
            return
        if submit_with_enter_ref[0]:
            event.current_buffer.validate_and_handle()
        else:
            event.current_buffer.insert_text("\n")

    @kb.add("c-l")
    def _clear_screen(event: KeyPressEvent) -> None:
        event.app.renderer.clear()

    return kb


class SlashAndEmojiCompleter(Completer):
    """Autocomplete `/` CLI/OS commands and `:shortcode:` emojis."""

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        text = document.text_before_cursor

        if text.startswith("/") and " " not in text and "\n" not in text:
            prefix = text.lower()
            for cmd in sorted(ALL_COMMANDS):
                if cmd.startswith(prefix):
                    yield Completion(
                        cmd,
                        start_position=-len(text),
                        display=cmd,
                        display_meta=ALL_COMMANDS[cmd],
                    )
            return

        match = _EMOJI_TOKEN_RE.search(text)
        if match:
            query = match.group(1).lower()
            token_len = len(match.group(0))
            for code in sorted(EMOJI_MAP):
                if query in code:
                    emoji = EMOJI_MAP[code]
                    yield Completion(
                        f":{code}:",
                        start_position=-token_len,
                        display=f"{emoji} :{code}:",
                        display_meta=emoji,
                    )


def copy_to_clipboard(text: str) -> bool:
    """Copy text to the OS clipboard cleanly with Unicode support."""
    if sys.platform == "win32":
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
                    "Set-Clipboard -Value ([Console]::In.ReadToEnd())",
                ],
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=5,
            )
            if proc.returncode == 0:
                return True
        except Exception:
            pass
        try:
            proc = subprocess.run(
                ["clip.exe"],
                input=text.encode("utf-16-le"),
                capture_output=True,
                timeout=5,
            )
            return proc.returncode == 0
        except Exception:
            return False

    for cmd in (["pbcopy"], ["xclip", "-selection", "clipboard"], ["wl-copy"]):
        try:
            proc = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True, timeout=5)
            if proc.returncode == 0:
                return True
        except Exception:
            continue
    return False


class AiosReplApp:
    """Interactive terminal chat application for `asm-llm OS`."""

    def __init__(
        self,
        transport: SerialTransport | None = None,
        raw_mode: bool = False,
        no_color: bool = False,
        history_path: Path | None = None,
        tools_enabled: bool = True,
        auto_approve: bool = False,
        cwd: Path | None = None,
        max_tool_steps: int = 4,
        workflow_mode: str = "on",
        max_retries: int = 3,
        auto_render: bool = True,
        init_temp: float | None = None,
        init_topp: float | None = None,
        init_seed: str | None = None,
    ) -> None:
        if workflow_mode not in {"on", "fast", "off"}:
            raise ValueError(f"Invalid workflow_mode: {workflow_mode!r}")
        self.transport: SerialTransport = transport or BareMetalSerialTransport()
        self.raw_mode = raw_mode
        self.auto_render = auto_render
        model_label, default_ctx_max = VM_DEFAULTS.get(
            transport.vmid, ("Bare-Metal LLM", 2048)
        )
        self.model_label = model_label
        self.think_mode = False
        self.temp = 0.0
        self.topp = 0.95
        self.seed = "42"
        self._pending_sampling_cmds: list[str] = []
        if init_temp is not None:
            self._pending_sampling_cmds.append(f"/temp {init_temp:g}")
        if init_topp is not None:
            self._pending_sampling_cmds.append(f"/topp {init_topp:g}")
        if init_seed is not None:
            self._pending_sampling_cmds.append(f"/seed {init_seed}")
        self.submit_with_enter_ref = [True]
        self.ctx_used = 0
        self.ctx_max = default_ctx_max
        self.vm_status_str = "unknown"
        self.last_prompt: str | None = None
        self.last_think: str = ""
        self.last_answer: str = ""
        self.last_stats: TurnStats | None = None
        self.last_latency_s: float | None = None
        self.history_turns: list[dict[str, object]] = []
        self.prompt_history: list[str] = []
        self.history_path = history_path or (Path.home() / ".aios_cli_history")
        self.tools_enabled = tools_enabled
        self.auto_approve = auto_approve
        self.max_tool_steps = max_tool_steps
        self.workflow_mode = workflow_mode
        self.max_retries = max(1, max_retries)
        self.tool_executor = ToolExecutor(cwd=cwd)
        self.tools_primed = False
        self.console = Console(no_color=no_color, highlight=not no_color)

    def _print_banner(self) -> None:
        try:
            self.vm_status_str = self.transport.vm_status()
        except Exception as exc:
            self.vm_status_str = f"unreachable ({exc})"

        info = Text()
        info.append("AIOS CLI", style="bold cyan")
        info.append(f" · Bare-Metal {self.model_label} over Proxmox Serial\n", style="bold white")
        info.append(
            f"VM {self.transport.vmid}@{self.transport.host} ({self.vm_status_str})\n",
            style="dim",
        )
        info.append(
            "Enter = odeslat · Shift+Enter / Ctrl+J = nový řádek · /help = příkazy",
            style="green",
        )
        self.console.print(Panel(info, border_style="cyan", padding=(0, 1)))

    def _render_help_table(self) -> None:
        table = Table(title="AIOS CLI Příkazy", border_style="cyan", show_lines=False)
        table.add_column("Příkaz", style="bold cyan", no_wrap=True)
        table.add_column("Typ", style="magenta", no_wrap=True)
        table.add_column("Popis", style="white")
        for cmd, desc in LOCAL_COMMANDS.items():
            table.add_row(cmd, "local", desc)
        for cmd, desc in REMOTE_COMMANDS.items():
            table.add_row(cmd, "remote OS", desc)
        self.console.print(table)

    def _render_emoji_table(self, query: str) -> None:
        matches = search_emojis(query)
        if not matches:
            self.console.print(f"[yellow]Žádné emoji neodpovídá '{query}'.[/yellow]")
            return
        table = Table(title=f"Emoji shortcodes ({len(matches)})", border_style="dim cyan")
        for _ in range(3):
            table.add_column("Emoji", justify="center", no_wrap=True)
            table.add_column("Shortcode", style="cyan", no_wrap=True)
        rows = matches[:60]
        for i in range(0, len(rows), 3):
            chunk = rows[i : i + 3]
            cells: list[str] = []
            for code, emoji in chunk:
                cells.extend([emoji, f":{code}:"])
            while len(cells) < 6:
                cells.extend(["", ""])
            table.add_row(*cells)
        self.console.print(table)

    def _save_markdown(self, path_str: str | None) -> Path:
        target = Path(
            path_str or f"aios_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        )
        lines = [f"# AIOS Chat ({datetime.now().isoformat(timespec='seconds')})\n"]
        for i, turn in enumerate(self.history_turns, 1):
            lines.append(f"## Turn {i}\n")
            lines.append(f"**User:**\n\n{turn['prompt']}\n")
            lines.append(f"**Assistant:**\n\n{turn['answer']}\n")
        target.write_text("\n".join(lines), encoding="utf-8")
        return target

    def _export_json(self, path_str: str | None) -> Path:
        target = Path(
            path_str or f"aios_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        payload = {
            "vmid": self.transport.vmid,
            "host": self.transport.host,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "turns": self.history_turns,
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return target

    def _stream_turn(self, line: str, history_prompt: str) -> tuple[TurnResult, str, str]:
        """Stream one serial line append-only without flicker and update turn metrics/history."""
        renderer = AppendOnlyStreamRenderer(self.console, raw_mode=self.raw_mode)
        result = self.transport.send_line(line, on_chunk=renderer.feed)
        renderer.finish(result.answer)

        final_display = expand_shortcodes(result.answer)
        think_txt, ans_txt, _ = split_think_and_answer(final_display)

        if self.auto_render and not self.raw_mode and (think_txt or ans_txt):
            self.console.rule("Markdown", style="dim cyan")
            self.console.print(
                render_turn_group(
                    think_txt,
                    ans_txt,
                    False,
                    False,
                    result.stats,
                    result.elapsed_s,
                )
            )
        elif result.stats is not None:
            self.console.print(format_stats_footer(result.stats, result.elapsed_s))
        self.console.print()

        if result.stats is not None:
            self.ctx_used = result.stats.ctx_used
            if result.stats.ctx_max:
                self.ctx_max = result.stats.ctx_max
            self.last_stats = result.stats
        self.last_latency_s = result.elapsed_s
        self.last_think = think_txt
        self.last_answer = ans_txt or final_display

        if "[chat] context full, resetting KV-cache" in result.raw_text:
            self.tools_primed = False
        mode_match = _SAMPLING_MODE_RE.search(result.raw_text)
        if mode_match:
            self.temp = float(mode_match.group(1))
            self.topp = float(mode_match.group(2))
            self.seed = mode_match.group(3)

        self.history_turns.append(
            {
                "prompt": history_prompt,
                "sent_line": line,
                "answer": final_display,
                "elapsed_s": round(result.elapsed_s, 3),
                "stats": (
                    {
                        "prefill_tok": result.stats.prefill_tok,
                        "prefill_tps": result.stats.prefill_tps,
                        "decode_tok": result.stats.decode_tok,
                        "decode_tps": result.stats.decode_tps,
                        "cores": result.stats.cores,
                        "ctx_used": result.stats.ctx_used,
                        "ctx_max": result.stats.ctx_max,
                    }
                    if result.stats
                    else None
                ),
            }
        )
        return result, ans_txt, final_display

    def _print_tool_call(self, call: ToolCall) -> None:
        args_json = json.dumps(call.arguments, ensure_ascii=False, indent=2)
        self.console.print(
            Panel(
                Text(args_json, style="cyan"),
                title=f"🔧 Tool Call: {call.name}",
                title_align="left",
                border_style="yellow",
                padding=(0, 1),
            )
        )

    def _print_tool_result(self, result: ToolResult, title: str | None = None) -> None:
        heading = title or (f"✅ Tool Result: {result.name}" if result.ok else f"❌ Tool Error: {result.name}")
        border = "green" if result.ok else "red"
        self.console.print(
            Panel(
                Text(result.output),
                title=heading,
                title_align="left",
                border_style=border,
                padding=(0, 1),
            )
        )

    def _confirm_tool_call(self, call: ToolCall, confirm_tool_fn=None) -> bool:
        if confirm_tool_fn is not None:
            answer = str(confirm_tool_fn(call))
        else:
            answer = input(f"Spustit {call.name}? [y/N/a(lways)]: ")
        choice = answer.strip().lower()
        if choice in {"a", "always"}:
            self.auto_approve = True
            return True
        return choice in {"y", "yes"}

    def _handle_tools_command(self, arg: str) -> None:
        sub = arg.strip().lower()
        if sub == "on":
            self.tools_enabled = True
            self.console.print("[green]Lokální nástroje zapnuty.[/green]")
            return
        if sub == "off":
            self.tools_enabled = False
            self.tools_primed = False
            self.console.print("[yellow]Lokální nástroje vypnuty.[/yellow]")
            return
        if sub == "auto":
            self.tools_enabled = True
            self.auto_approve = True
            self.console.print("[green]Lokální nástroje: AUTO-APPROVE zapnuto.[/green]")
            return
        if sub == "ask":
            self.auto_approve = False
            self.console.print("[cyan]Lokální nástroje: vyžadovat potvrzení pro mutující akce.[/cyan]")
            return
        if sub in {"", "list"}:
            state = "OFF" if not self.tools_enabled else ("AUTO" if self.auto_approve else "ASK")
            self.console.print(
                f"[cyan]Tools: {state}[/cyan] · primed={self.tools_primed} · cwd={self.tool_executor.cwd}"
            )
            table = Table(title="Lokální nástroje", border_style="cyan", show_lines=False)
            table.add_column("Nástroj", style="bold cyan", no_wrap=True)
            table.add_column("Režim", style="magenta", no_wrap=True)
            table.add_column("Signatura", style="white")
            table.add_column("Popis", style="dim")
            for spec in TOOL_SPECS.values():
                table.add_row(
                    spec.name,
                    "mutating" if spec.mutating else "read-only",
                    spec.signature,
                    spec.description,
                )
            self.console.print(table)
            return
        self.console.print("[yellow]Použití: /tools [on|off|auto|ask|list][/yellow]")

    def _handle_workflow_command(self, arg: str) -> None:
        sub = arg.strip().lower()
        if sub in {"on", "fast", "off"}:
            self.workflow_mode = sub
            self.console.print(
                f"[green]Workflow režim: {self.workflow_mode.upper()} (max_retries={self.max_retries})[/green]"
            )
            return
        if sub in {"", "status"}:
            self.console.print(
                f"[cyan]Workflow: {self.workflow_mode.upper()}[/cyan] · max_retries={self.max_retries}"
            )
            return
        self.console.print("[yellow]Použití: /workflow [on|fast|off|status][/yellow]")

    def _handle_cwd_command(self, arg: str) -> None:
        if not arg:
            self.console.print(f"[cyan]CWD: {self.tool_executor.cwd}[/cyan]")
            return
        candidate = Path(arg.strip('"').strip("'"))
        target = candidate.resolve() if candidate.is_absolute() else (self.tool_executor.cwd / candidate).resolve()
        if not target.is_dir():
            self.console.print(f"[red]Adresář nenalezen: {target}[/red]")
            return
        self.tool_executor.cwd = target
        self.console.print(f"[green]CWD nastaven na: {target}[/green]")

    def _handle_ps_command(self, cmd: str, arg: str) -> None:
        if not arg:
            self.console.print("[yellow]Použití: /ps <příkaz> (nebo /ps! <příkaz> pro předání modelu)[/yellow]")
            return
        res = self.tool_executor.execute(ToolCall(name="powershell", arguments={"command": arg}))
        self._print_tool_result(
            res,
            title="✅ PowerShell" if res.ok else "❌ PowerShell",
        )
        if cmd == "/ps!":
            self.send_and_render(format_tool_result_for_model(res))

    def _handle_read_command(self, arg: str) -> None:
        if not arg:
            self.console.print("[yellow]Použití: /read <cesta>[/yellow]")
            return
        path_arg = arg.strip('"').strip("'")
        res = self.tool_executor.execute(ToolCall(name="read_file", arguments={"path": path_arg}))
        self._print_tool_result(
            res,
            title=f"📄 {path_arg}" if res.ok else f"❌ read_file: {path_arg}",
        )

    def _run_tool_loop(
        self,
        result: TurnResult,
        ans_txt: str,
        confirm_tool_fn=None,
    ) -> tuple[TurnResult, str, list[tuple[ToolCall, ToolResult]]]:
        """Execute up to `self.max_tool_steps` tool calls emitted by the model."""
        attempt_tools: list[tuple[ToolCall, ToolResult]] = []
        tool_calls = parse_tool_calls(ans_txt)
        steps = 0
        while tool_calls and steps < self.max_tool_steps:
            steps += 1
            call = tool_calls[0]
            self._print_tool_call(call)

            spec = TOOL_SPECS[call.name]
            if spec.mutating and not self.auto_approve:
                if self._confirm_tool_call(call, confirm_tool_fn=confirm_tool_fn):
                    res = self.tool_executor.execute(call)
                else:
                    res = ToolResult(name=call.name, ok=False, output="Denied by user")
            else:
                res = self.tool_executor.execute(call)

            attempt_tools.append((call, res))
            self._print_tool_result(res)
            followup_prompt = format_tool_result_for_model(res)
            followup_line, _, _ = prepare_serial_line(followup_prompt)
            result, ans_txt, _ = self._stream_turn(
                followup_line,
                history_prompt=followup_prompt,
            )
            tool_calls = parse_tool_calls(ans_txt)
        return result, ans_txt, attempt_tools

    def _run_llm_sanity_check(
        self,
        user_prompt: str,
        attempt_tools: list[tuple[ToolCall, ToolResult]],
        candidate_answer: str,
    ) -> tuple[bool, str]:
        """Run a compact LLM sanity check comparing answer to the last tool result."""
        last_call, last_res = attempt_tools[-1]
        status = "ok" if last_res.ok else "error"
        last_tool_summary = f"{last_call.name}({status}): {last_res.output}"
        sanity_prompt = build_llm_sanity_prompt(
            user_prompt, last_tool_summary, candidate_answer
        )
        sanity_line, _, _ = prepare_serial_line(sanity_prompt)
        sanity_res = self.transport.send_line(sanity_line)
        if sanity_res.stats is not None:
            self.ctx_used = sanity_res.stats.ctx_used
            if sanity_res.stats.ctx_max:
                self.ctx_max = sanity_res.stats.ctx_max
        if "[chat] context full, resetting KV-cache" in sanity_res.raw_text:
            self.tools_primed = False
        return parse_llm_sanity_verdict(sanity_res.answer)

    def send_and_render(self, prompt: str, confirm_tool_fn=None) -> TurnResult | None:
        """Prepare prompt, stream response append-only, run tool/workflow loop, and record state."""
        expanded = expand_shortcodes(prompt)
        stripped = expanded.strip()
        if not stripped:
            return None

        cmd_token = stripped.split(maxsplit=1)[0].lower()
        is_remote_cmd = cmd_token in _REMOTE_OS_COMMANDS

        if not (self.tools_enabled and not is_remote_cmd and self.workflow_mode != "off"):
            will_prime = self.tools_enabled and not self.tools_primed and not is_remote_cmd
            wire_source = f"{build_tool_primer()} User: {expanded}" if will_prime else expanded

            line, was_multiline, was_truncated = prepare_serial_line(wire_source)
            if not line.strip():
                return None

            if will_prime:
                self.tools_primed = True

            if was_multiline:
                self.console.print(
                    "[dim]Pozn.: víceřádkový prompt byl sloučen mezerami pro jednořádkovou sériovou konzoli.[/dim]"
                )
            if was_truncated:
                self.console.print(
                    "[yellow]Varování: prompt překročil 1023 B limit a byl bezpečně zkrácen na hranici UTF-8 znaku.[/yellow]"
                )

            self.last_prompt = prompt
            self.prompt_history.append(prompt)

            result, ans_txt, _ = self._stream_turn(line, history_prompt=prompt)

            cmd = stripped
            if cmd == "/think":
                self.think_mode = True
            elif cmd == "/nothink":
                self.think_mode = False
            elif cmd in {"/clear", "/new", "/reset"}:
                self.ctx_used = 0
                self.tools_primed = False
            elif cmd == "/bench":
                self.tools_primed = False

            if self.tools_enabled and not is_remote_cmd:
                result, _, _ = self._run_tool_loop(
                    result, ans_txt, confirm_tool_fn=confirm_tool_fn
                )

            return result

        self.last_prompt = prompt
        self.prompt_history.append(prompt)

        hints = detect_task_hints(expanded, self.tool_executor.cwd)
        if hints.needs_tool:
            self.console.print(f"[dim]🧭 Workflow: {hints.suggested_tool_hint}[/dim]")

        next_body = (
            f"{hints.suggested_tool_hint} {expanded}".strip()
            if hints.suggested_tool_hint
            else expanded
        )
        result: TurnResult | None = None

        for attempt in range(1, self.max_retries + 1):
            will_prime = hints.needs_tool and not self.tools_primed
            wire_source = (
                f"{build_tool_primer()} User: {next_body}" if will_prime else next_body
            )
            line, was_multiline, was_truncated = prepare_serial_line(wire_source)
            if not line.strip():
                return result

            if will_prime:
                self.tools_primed = True

            if attempt == 1:
                if was_multiline:
                    self.console.print(
                        "[dim]Pozn.: víceřádkový prompt byl sloučen mezerami pro jednořádkovou sériovou konzoli.[/dim]"
                    )
                if was_truncated:
                    self.console.print(
                        "[yellow]Varování: prompt překročil 1023 B limit a byl bezpečně zkrácen na hranici UTF-8 znaku.[/yellow]"
                    )

            result, ans_txt, _ = self._stream_turn(
                line, history_prompt=prompt if attempt == 1 else next_body
            )
            result, ans_txt, attempt_tools = self._run_tool_loop(
                result, ans_txt, confirm_tool_fn=confirm_tool_fn
            )

            ok, reason = deterministic_sanity_check(
                expanded, ans_txt, attempt_tools, hints, sent_prompt=line
            )
            if ok and self.workflow_mode == "on" and attempt_tools:
                ok, reason = self._run_llm_sanity_check(
                    expanded, attempt_tools, ans_txt
                )
                if ok:
                    self.console.print("[green]✔ Sanity check: OK[/green]")
                else:
                    self.console.print(
                        f"[yellow]🔄 Sanity check: RETRY ({reason})[/yellow]"
                    )

            if ok:
                break

            if attempt < self.max_retries:
                self.console.print(
                    f"[yellow]🔄 Pokus {attempt}/{self.max_retries} neprošel ({reason}) — zkouším znovu...[/yellow]"
                )
                if (
                    reason
                    in {
                        "fabricated tool output",
                        "unexecuted tool_call in answer",
                        "echoed user question",
                        "echoed prompt",
                    }
                    or self.ctx_used > int(self.ctx_max * 0.55)
                ):
                    self.transport.send_line("/clear")
                    self.ctx_used = 0
                    self.tools_primed = False
                next_body = build_retry_prompt(
                    expanded, reason, hints, attempt + 1, previous_answer=ans_txt
                )

        return result

    def handle_input(self, raw_input: str, confirm_fn=None) -> bool:
        """Handle a single user input string. Returns False to exit REPL."""
        stripped = raw_input.strip()
        if not stripped:
            return True

        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/exit", "/quit"}:
            self.console.print("[dim]Ukončuji AIOS CLI (VM běží dál).[/dim]")
            return False

        if cmd == "/help":
            self._render_help_table()
            return True

        if cmd == "/tools":
            self._handle_tools_command(arg)
            return True

        if cmd == "/workflow":
            self._handle_workflow_command(arg)
            return True

        if cmd == "/cwd":
            self._handle_cwd_command(arg)
            return True

        if cmd in {"/ps", "/ps!"}:
            self._handle_ps_command(cmd, arg)
            return True

        if cmd == "/read":
            self._handle_read_command(arg)
            return True

        if cmd == "/raw":
            self.raw_mode = not self.raw_mode
            mode_label = "RAW" if self.raw_mode else "Markdown"
            self.console.print(f"[cyan]Režim zobrazení: {mode_label}[/cyan]")
            return True

        if cmd == "/multiline":
            self.submit_with_enter_ref[0] = not self.submit_with_enter_ref[0]
            if self.submit_with_enter_ref[0]:
                self.console.print(
                    "[cyan]Enter = odeslat · Shift+Enter / Ctrl+J / Alt+Enter = nový řádek[/cyan]"
                )
            else:
                self.console.print(
                    "[cyan]Enter = nový řádek · Alt+Enter = odeslat[/cyan]"
                )
            return True

        if cmd == "/emoji":
            self._render_emoji_table(arg)
            return True

        if cmd == "/history":
            if not self.prompt_history:
                self.console.print("[dim]Historie je zatím prázdná.[/dim]")
            else:
                for idx, item in enumerate(self.prompt_history[-15:], 1):
                    preview = item.replace("\n", " ↵ ")
                    self.console.print(f"[cyan]{idx:2d}.[/cyan] {preview}")
            return True

        if cmd == "/render":
            render_arg = arg.strip().lower()
            if render_arg == "on":
                self.auto_render = True
                self.console.print("[cyan]Automatické vykreslení Markdownu po odpovědi: ON[/cyan]")
                return True
            if render_arg == "off":
                self.auto_render = False
                self.console.print("[cyan]Automatické vykreslení Markdownu po odpovědi: OFF[/cyan]")
                return True
            if render_arg:
                self.console.print("[yellow]Použití: /render [on|off][/yellow]")
                return True
            if not self.last_answer and not self.last_think:
                self.console.print("[yellow]Zatím není žádná odpověď k vykreslení.[/yellow]")
                return True
            self.console.print(
                render_turn_group(
                    self.last_think,
                    self.last_answer,
                    False,
                    False,
                    self.last_stats,
                    self.last_latency_s,
                )
            )
            return True

        if cmd == "/copy":
            if not self.last_answer:
                self.console.print("[yellow]Zatím není žádná odpověď ke zkopírování.[/yellow]")
                return True
            usage_msg = (
                "[yellow]Použití: /copy [code [n|all|*] [soubor]] "
                "(n=0 poslední blok, n=1 předposlední, all/* všechny bloky)[/yellow]"
            )
            head_parts = arg.split(maxsplit=1)
            target_file: Path | None = None
            if head_parts and head_parts[0].lower() == "code":
                rest = head_parts[1].strip() if len(head_parts) > 1 else ""
                if not rest:
                    selector = "0"
                    raw_file = ""
                else:
                    sub_parts = rest.split(maxsplit=1)
                    selector = sub_parts[0]
                    raw_file = sub_parts[1].strip() if len(sub_parts) > 1 else ""

                is_all = selector.lower() in {"all", "*"}
                if not is_all and not selector.isdigit():
                    self.console.print(usage_msg)
                    return True

                if raw_file:
                    clean_path = raw_file.strip('"').strip("'")
                    candidate = Path(clean_path)
                    target_file = (
                        candidate if candidate.is_absolute() else (self.tool_executor.cwd / candidate)
                    )

                blocks = extract_code_blocks(self.last_answer)
                if not blocks:
                    self.console.print("[yellow]V poslední odpovědi není žádný code blok.[/yellow]")
                    return True

                if is_all:
                    payload = "\n\n".join(code for _, code in blocks)
                    label = f"Všechny code bloky ({len(blocks)})"
                else:
                    n = int(selector)
                    if n >= len(blocks):
                        self.console.print(
                            f"[yellow]Code blok #{n} od konce neexistuje (dostupné: 0..{len(blocks) - 1}, celkem {len(blocks)}).[/yellow]"
                        )
                        return True
                    lang, payload = blocks[len(blocks) - 1 - n]
                    label = f"Code blok #{n} od konce ({lang or 'text'}, z {len(blocks)})"
            elif head_parts:
                self.console.print(usage_msg)
                return True
            else:
                payload = self.last_answer
                label = "Poslední odpověď"

            if target_file is not None:
                try:
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    text_out = payload if payload.endswith("\n") else payload + "\n"
                    target_file.write_text(text_out, encoding="utf-8")
                except OSError as exc:
                    self.console.print(f"[red]Nepodařilo se uložit soubor {target_file}: {exc}[/red]")
                    return True
                written = len(text_out.encode("utf-8"))
                self.console.print(f"[green]{label} uložen do {target_file} ({written} B).[/green]")
                return True

            if copy_to_clipboard(payload):
                self.console.print(f"[green]{label} zkopírován(a) do schránky ({len(payload)} znaků).[/green]")
            else:
                self.console.print("[red]Nepodařilo se zapsat do schránky.[/red]")
            return True

        if cmd == "/save":
            saved_path = self._save_markdown(arg or None)
            self.console.print(f"[green]Konverzace uložena do {saved_path}[/green]")
            return True

        if cmd == "/export":
            exported_path = self._export_json(arg or None)
            self.console.print(f"[green]JSON přepis uložen do {exported_path}[/green]")
            return True

        if cmd == "/status":
            try:
                self.vm_status_str = self.transport.vm_status()
            except Exception as exc:
                self.vm_status_str = f"error: {exc}"
            lat = f"{self.last_latency_s:.2f}s" if self.last_latency_s is not None else "n/a"
            tools_state = "OFF" if not self.tools_enabled else ("AUTO" if self.auto_approve else "ASK")
            self.console.print(
                f"[cyan]VM {self.transport.vmid}@{self.transport.host}[/cyan] · "
                f"{self.vm_status_str} · ctx={self.ctx_used}/{self.ctx_max} · "
                f"think={'ON' if self.think_mode else 'OFF'} · "
                f"temp={self.temp:.2f} · topp={self.topp:.2f} · seed={self.seed} · "
                f"tools={tools_state} · "
                f"WF:{self.workflow_mode.upper()} · "
                f"view={'RAW' if self.raw_mode else 'MD'} · auto_render={'ON' if self.auto_render else 'OFF'} · last={lat}"
            )
            return True

        if cmd == "/font":
            try:
                from .font_setup import install_obel_mono  # type: ignore[import-not-found]
            except ImportError:
                self.console.print(
                    "[yellow]Modul font_setup není dostupný; Obel Mono nainstaluj ručně nebo přes launcher.[/yellow]"
                )
                return True
            install_obel_mono()
            return True

        if cmd == "/retry":
            if not self.last_prompt:
                self.console.print("[yellow]Není co opakovat.[/yellow]")
                return True
            self.send_and_render(self.last_prompt)
            return True

        if cmd == "/file":
            if not arg:
                self.console.print("[yellow]Použití: /file <cesta>[/yellow]")
                return True
            file_path = Path(arg.strip('"').strip("'"))
            if not file_path.is_file():
                self.console.print(f"[red]Soubor nenalezen: {file_path}[/red]")
                return True
            content = file_path.read_text(encoding="utf-8", errors="replace")
            raw_bytes = len(content.encode("utf-8"))
            self.console.print(f"[dim]Načten soubor {file_path} ({raw_bytes} B)[/dim]")
            self.send_and_render(content)
            return True

        if cmd == "/halt":
            if confirm_fn is not None:
                answer = confirm_fn()
            else:
                answer = input("Opravdu vypnout bare-metal VM (/halt)? [y/N]: ")
            if answer.strip().lower() != "y":
                self.console.print("[dim]/halt zrušen.[/dim]")
                return True
            self.send_and_render("/halt")
            return False

        self.send_and_render(raw_input)
        return True

    def _terminal_columns(self) -> int:
        app = get_app_or_none()
        if app is not None:
            try:
                cols = int(app.output.get_size().columns)
                if cols > 0:
                    return cols
            except Exception:
                pass
        return shutil.get_terminal_size(fallback=(120, 24)).columns

    def _bottom_toolbar(self, buffer_text: str, width: int | None = None) -> HTML:
        byte_len = len(prepare_serial_line(expand_shortcodes(buffer_text))[0].encode("utf-8"))
        mode_think = "THINK" if self.think_mode else "DIRECT"
        if self.temp > 0.0:
            mode_think = f"{mode_think}·T:{self.temp:g}"
        mode_view = "RAW" if self.raw_mode else ("MD+R" if self.auto_render else "MD")
        mode_tools = (
            "TOOLS:OFF"
            if not self.tools_enabled
            else ("TOOLS:AUTO" if self.auto_approve else "TOOLS:ASK")
        )
        mode_wf = f"WF:{self.workflow_mode.upper()}"
        hint = (
            "Enter=odeslat · Shift+Enter/Ctrl+J=nový řádek"
            if self.submit_with_enter_ref[0]
            else "Enter=nový řádek · Alt+Enter=odeslat"
        )
        left_plain = (
            f" VM {self.transport.vmid}@{self.transport.host} | "
            f"ctx {self.ctx_used}/{self.ctx_max} | "
            f"{mode_think} | {mode_view} | {mode_tools} | {mode_wf} | "
            f"{byte_len} B/1023 | {hint}"
        )
        left_html = (
            f" <b>VM {html.escape(str(self.transport.vmid))}@{html.escape(self.transport.host)}</b> | "
            f"ctx {self.ctx_used}/{self.ctx_max} | "
            f"{mode_think} | {mode_view} | {mode_tools} | {mode_wf} | "
            f"{byte_len} B/1023 | {html.escape(hint)}"
        )

        cwd_str = str(self.tool_executor.cwd)
        cols = width if width is not None else self._terminal_columns()
        avail = cols - len(left_plain) - 2
        if avail >= 6:
            right_text = cwd_str if len(cwd_str) <= avail else f"…{cwd_str[-(avail - 1):]}"
            gap = max(1, cols - len(left_plain) - len(right_text) - 1)
            return HTML(f"{left_html}{' ' * gap}{html.escape(right_text)} ")
        return HTML(f"{left_html} | {html.escape(cwd_str)} ")

    def _apply_initial_sampling(self) -> None:
        if not self._pending_sampling_cmds:
            return
        cmds = self._pending_sampling_cmds[:]
        self._pending_sampling_cmds.clear()
        for cmd_line in cmds:
            res = self.transport.send_line(cmd_line)
            m = _SAMPLING_MODE_RE.search(res.raw_text)
            if m:
                self.temp = float(m.group(1))
                self.topp = float(m.group(2))
                self.seed = m.group(3)

    def run_once(self, prompt: str) -> int:
        """Run a single prompt non-interactively and exit."""
        try:
            self._apply_initial_sampling()
            self.send_and_render(prompt)
            return 0
        except Exception as exc:
            self.console.print(f"[red]Chyba: {exc}[/red]")
            return 1

    def run_repl(self) -> int:
        """Start interactive prompt_toolkit REPL loop."""
        self._apply_initial_sampling()
        self._print_banner()
        kb = build_key_bindings(self.submit_with_enter_ref)
        session: PromptSession[str] = PromptSession(
            history=FileHistory(str(self.history_path)),
            auto_suggest=AutoSuggestFromHistory(),
            completer=SlashAndEmojiCompleter(),
            complete_while_typing=True,
            multiline=True,
            key_bindings=kb,
        )

        while True:
            try:
                user_text = session.prompt(
                    HTML("<ansicyan><b>asm-llm&gt; </b></ansicyan>"),
                    bottom_toolbar=lambda: self._bottom_toolbar(
                        session.default_buffer.text if session.default_buffer else ""
                    ),
                )
            except KeyboardInterrupt:
                self.console.print("[dim]^C (pro ukončení použij /exit nebo Ctrl+D)[/dim]")
                continue
            except EOFError:
                self.console.print("[dim]Ukončuji AIOS CLI.[/dim]")
                return 0

            try:
                should_continue = self.handle_input(user_text)
            except Exception as exc:
                self.console.print(f"[red]Chyba komunikace: {exc}[/red]")
                continue

            if not should_continue:
                return 0
