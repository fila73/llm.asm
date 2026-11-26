"""Interactive REPL, key bindings, completions, and local/remote commands."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .emoji_utils import EMOJI_MAP, expand_shortcodes, search_emojis
from .markdown_view import extract_code_blocks, render_turn_group, split_think_and_answer
from .transport import (
    BareMetalSerialTransport,
    SerialTransport,
    TurnResult,
    TurnStats,
    prepare_serial_line,
)

LOCAL_COMMANDS: dict[str, str] = {
    "/copy": "Zkopíruje poslední odpověď (nebo '/copy code' pro blok kódu)",
    "/save": "Uloží celou konverzaci jako Markdown (/save [soubor.md])",
    "/export": "Uloží JSON přepis konverzace (/export [soubor.json])",
    "/file": "Načte lokální soubor jako prompt (/file <cesta>)",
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
    "/bench": "Spustí vestavěný benchmark na bare-metal OS",
    "/think": "Zapne Qwen3 <think> uvažování",
    "/nothink": "Vypne <think> (přímá odpověď)",
    "/clear": "Vymaže KV-cache konverzaci v OS",
    "/help": "Zobrazí přehled lokálních i vzdálených příkazů",
    "/halt": "Vypne bare-metal VM (vyžaduje potvrzení y)",
}

ALL_COMMANDS: dict[str, str] = {**LOCAL_COMMANDS, **REMOTE_COMMANDS}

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
    ) -> None:
        self.transport: SerialTransport = transport or BareMetalSerialTransport()
        self.raw_mode = raw_mode
        self.think_mode = False
        self.submit_with_enter_ref = [True]
        self.ctx_used = 0
        self.ctx_max = 2048
        self.vm_status_str = "unknown"
        self.last_prompt: str | None = None
        self.last_answer: str = ""
        self.last_stats: TurnStats | None = None
        self.last_latency_s: float | None = None
        self.history_turns: list[dict[str, object]] = []
        self.prompt_history: list[str] = []
        self.history_path = history_path or (Path.home() / ".aios_cli_history")
        self.console = Console(no_color=no_color, highlight=not no_color)

    def _print_banner(self) -> None:
        try:
            self.vm_status_str = self.transport.vm_status()
        except Exception as exc:
            self.vm_status_str = f"unreachable ({exc})"

        info = Text()
        info.append("AIOS CLI", style="bold cyan")
        info.append(" · Bare-Metal Qwen3-0.6B over Proxmox Serial\n", style="bold white")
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

    def send_and_render(self, prompt: str) -> TurnResult | None:
        """Prepare prompt, stream response with Rich Live, and record turn state."""
        expanded = expand_shortcodes(prompt)
        line, was_multiline, was_truncated = prepare_serial_line(expanded)
        if not line.strip():
            return None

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

        initial_group = render_turn_group("", "", False, self.raw_mode, None)
        with Live(
            initial_group,
            console=self.console,
            refresh_per_second=12,
            transient=False,
        ) as live:

            def _on_chunk(clean_so_far: str) -> None:
                display_text = expand_shortcodes(clean_so_far)
                think_txt, ans_txt, is_thinking = split_think_and_answer(display_text)
                live.update(
                    render_turn_group(
                        think_txt, ans_txt, is_thinking, self.raw_mode, None
                    )
                )

            result = self.transport.send_line(line, on_chunk=_on_chunk)
            final_display = expand_shortcodes(result.answer)
            think_txt, ans_txt, is_thinking = split_think_and_answer(final_display)
            live.update(
                render_turn_group(
                    think_txt,
                    ans_txt,
                    is_thinking,
                    self.raw_mode,
                    result.stats,
                    result.elapsed_s,
                )
            )
        self.console.print()

        if result.stats is not None:
            self.ctx_used = result.stats.ctx_used
            if result.stats.ctx_max:
                self.ctx_max = result.stats.ctx_max
            self.last_stats = result.stats
        self.last_latency_s = result.elapsed_s
        self.last_answer = ans_txt or final_display

        cmd = line.strip()
        if cmd == "/think":
            self.think_mode = True
        elif cmd == "/nothink":
            self.think_mode = False
        elif cmd in {"/clear", "/new", "/reset"}:
            self.ctx_used = 0

        self.history_turns.append(
            {
                "prompt": prompt,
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

        if cmd == "/copy":
            if not self.last_answer:
                self.console.print("[yellow]Zatím není žádná odpověď ke zkopírování.[/yellow]")
                return True
            if arg.lower() == "code":
                blocks = extract_code_blocks(self.last_answer)
                if not blocks:
                    self.console.print("[yellow]V poslední odpovědi není žádný code blok.[/yellow]")
                    return True
                payload = blocks[-1][1]
                label = f"Poslední code blok ({blocks[-1][0] or 'text'})"
            else:
                payload = self.last_answer
                label = "Poslední odpověď"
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
            self.console.print(
                f"[cyan]VM {self.transport.vmid}@{self.transport.host}[/cyan] · "
                f"{self.vm_status_str} · ctx={self.ctx_used}/{self.ctx_max} · "
                f"think={'ON' if self.think_mode else 'OFF'} · "
                f"view={'RAW' if self.raw_mode else 'MD'} · last={lat}"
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

    def _bottom_toolbar(self, buffer_text: str) -> HTML:
        byte_len = len(prepare_serial_line(expand_shortcodes(buffer_text))[0].encode("utf-8"))
        mode_think = "THINK" if self.think_mode else "DIRECT"
        mode_view = "RAW" if self.raw_mode else "MD"
        hint = (
            "Enter=odeslat · Shift+Enter/Ctrl+J=nový řádek"
            if self.submit_with_enter_ref[0]
            else "Enter=nový řádek · Alt+Enter=odeslat"
        )
        return HTML(
            f" <b>VM {self.transport.vmid}@{self.transport.host}</b> | "
            f"ctx {self.ctx_used}/{self.ctx_max} | "
            f"{mode_think} | {mode_view} | "
            f"{byte_len} B/1023 | {hint} "
        )

    def run_once(self, prompt: str) -> int:
        """Run a single prompt non-interactively and exit."""
        try:
            self.send_and_render(prompt)
            return 0
        except Exception as exc:
            self.console.print(f"[red]Chyba: {exc}[/red]")
            return 1

    def run_repl(self) -> int:
        """Start interactive prompt_toolkit REPL loop."""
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
