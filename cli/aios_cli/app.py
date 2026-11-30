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
from .scratch import ScratchManager, file_link_markup
from .markdown_view import (
    AppendOnlyStreamRenderer,
    extract_code_blocks,
    format_stats_footer,
    is_pure_tool_call_text,
    render_turn_group,
    split_think_and_answer,
)
from .tools import (
    TOOL_RESULT_BYTES_DEFAULT,
    TOOL_RESULT_BYTES_MAX,
    TOOL_RESULT_BYTES_MIN,
    TOOL_RESULT_BYTES_SMALL,
    TOOL_SPECS,
    clamp_tool_result_bytes,
    ToolCall,
    ToolExecutor,
    ToolResult,
    build_tool_primer,
    format_tool_result_for_model,
    parse_tool_calls,
)
from .transport import (
    BareMetalSerialTransport,
    MockProxmoxController,
    MockTransport,
    ProxmoxController,
    ProxmoxControllerProtocol,
    SerialTransport,
    TurnResult,
    TurnStats,
    SERIAL_MAX_BYTES,
    prepare_serial_line,
)
from .vm_registry import (
    DEFAULT_SYSTEM_PROMPT,
    SYSTEM_PROMPT_AUTO,
    get_default_system_prompt,
    get_vm_profile,
    get_vm_short_tag,
    list_vm_profiles,
    resolve_vm_target,
)
from .trio import TrioPipeline, TrioRunResult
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
    "/tools": "Ovládání lokálních nástrojů (/tools [on|off|auto|ask|list|bytes [N|auto]])",
    "/workflow": "Ovládání multi-round workflow (/workflow [on|fast|off|status])",
    "/system": "Nastaví nebo zobrazí system prompt (/system [text|default|off])",
    "/vm": "Zobrazí registrované VM nebo přepne aktivní VM (/vm [id|alias|list])",
    "/coop": "Zapne/vypne inter-VM spolupráci (/coop [on|off|status])",
    "/delegate": "Pošle úkol jiné VM (/delegate <target> <úkol>, /delegate! vloží výsledek)",
    "/review": "Pošle poslední odpověď/kód ke kontrole jiné VM (/review [target])",
    "/mode": "Přepne skupinu VM na Proxmoxu (/mode [status|trio|superman])",
    "/trio": "Deterministický pipeline 254 spec -> 253 kód -> pytest -> 254 review (/trio <úkol>)",
    "/cwd": "Zobrazí nebo změní pracovní adresář nástrojů (/cwd [cesta])",
    "/scratch": "Správa sdíleného scratch/ prostoru (/scratch [list|path|clean [all]])",
    "/notes": "Sdílené poznámky v scratch/notes.md (/notes [show|add <text>|clear])",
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

_EMOJI_TOKEN_RE = re.compile(r":([a-z0-9_+-]*)$")

_CONTROL_CHARS_RE = re.compile("[\x00-\x08\x0b-\x1f\x7f]")


def strip_control_chars(text: str) -> str:
    """Drop C0 control characters (incl. ESC) except newline and tab, plus DEL."""
    return _CONTROL_CHARS_RE.sub("", text)


PEER_ALLOWED_TOOLS: frozenset[str] = frozenset({"write_file", "read_file", "run_pytest"})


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

        if text.startswith("@") and " " not in text and "\n" not in text:
            prefix = text[1:].lower()
            for profile in list_vm_profiles():
                primary_alias = profile.aliases[1] if len(profile.aliases) > 1 else str(profile.vmid)
                if primary_alias.startswith(prefix) or str(profile.vmid).startswith(prefix):
                    token = f"@{primary_alias}"
                    yield Completion(
                        token,
                        start_position=-len(text),
                        display=token,
                        display_meta=f"VM {profile.vmid} · {profile.model} ({profile.role})",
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
        system_prompt: str | None = None,
        coop_enabled: bool = True,
        proxmox: ProxmoxControllerProtocol | None = None,
        tool_result_bytes: int | None = None,
    ) -> None:
        if workflow_mode not in {"on", "fast", "off"}:
            raise ValueError(f"Invalid workflow_mode: {workflow_mode!r}")
        self.transport: SerialTransport = transport or BareMetalSerialTransport()
        self.raw_mode = raw_mode
        self.auto_render = auto_render
        self.coop_enabled = coop_enabled
        self.system_prompt: str | None = system_prompt
        self._system_synced_vmids: set[int] = set()
        if proxmox is not None:
            self.proxmox: ProxmoxControllerProtocol = proxmox
        elif isinstance(self.transport, MockTransport):
            self.proxmox = self.transport.proxmox or MockProxmoxController(
                host=self.transport.host,
                user=self.transport.user,
            )
        else:
            self.proxmox = ProxmoxController(
                host=self.transport.host,
                user=self.transport.user,
            )
        self.model_label = "Bare-Metal LLM"
        self.ctx_used = 0
        self.ctx_max = 2048
        self._sync_profile_metadata()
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
        self.session_approved: set[str] = set()
        self._active_confirm_fn = None
        self._trio_active = False
        self.max_tool_steps = max_tool_steps
        self.workflow_mode = workflow_mode
        self.max_retries = max(1, max_retries)
        self.cwd: Path = (cwd or Path.cwd()).resolve()
        self.scratch = ScratchManager(self.cwd / "scratch")
        self.tool_executor = ToolExecutor(
            cwd=self.cwd,
            peer_query_fn=self._tool_peer_query,
            scratch_root=self.scratch.root,
        )
        # None = follow the active VM's profile; an int is a user override (flag or /tools bytes).
        self.tool_result_bytes_override: int | None = (
            clamp_tool_result_bytes(tool_result_bytes) if tool_result_bytes is not None else None
        )
        self._apply_tool_result_limit()
        self.tools_primed = False
        self.console = Console(no_color=no_color, highlight=not no_color)

    def _sync_profile_metadata(self) -> None:
        profile = get_vm_profile(self.transport.vmid)
        if profile is not None:
            self.model_label = profile.model
            self.ctx_max = profile.ctx_max
        else:
            self.model_label = f"Bare-Metal VM {self.transport.vmid}"
            self.ctx_max = 40960 if self.transport.vmid >= 252 else 2048

    def _apply_tool_result_limit(self) -> None:
        """Set the tool-output budget for the active VM (user override wins)."""
        if self.tool_result_bytes_override is not None:
            limit = self.tool_result_bytes_override
        else:
            profile = get_vm_profile(self.transport.vmid)
            if profile is not None:
                limit = profile.tool_result_bytes
            else:
                limit = TOOL_RESULT_BYTES_DEFAULT if self.ctx_max > 2048 else TOOL_RESULT_BYTES_SMALL
        self.tool_executor.max_result_bytes = limit

    def _tool_line(self, res: ToolResult) -> str:
        """Format a tool result for the model within the active budget."""
        return format_tool_result_for_model(res, max_bytes=self.tool_executor.model_line_bytes)

    def _clone_transport_for_vm(self, vmid: int) -> SerialTransport:
        if hasattr(self.transport, "clone_for_vm"):
            return self.transport.clone_for_vm(vmid)
        return BareMetalSerialTransport(
            host=self.transport.host,
            user=self.transport.user,
            vmid=vmid,
        )

    def _effective_system_prompt(self, vmid: int) -> str | None:
        if self.system_prompt is None:
            return None
        if self.system_prompt == SYSTEM_PROMPT_AUTO:
            return get_default_system_prompt(vmid)
        return self.system_prompt

    def _ensure_system_prompt_synced(
        self,
        transport: SerialTransport | None = None,
        *,
        force: bool = False,
        warn_on_error: bool = False,
    ) -> None:
        target = transport or self.transport
        effective = self._effective_system_prompt(target.vmid)
        if effective is None:
            return
        if not force and target.vmid in self._system_synced_vmids:
            return
        raw_cmd = f"/system {effective}" if effective else "/system off"
        cmd_line, _, _ = prepare_serial_line(raw_cmd)
        try:
            target.send_line(cmd_line)
            self._system_synced_vmids.add(target.vmid)
        except Exception as exc:
            if warn_on_error:
                self.console.print(
                    f"[yellow]Pozn.: /system na VM {target.vmid} se nepodařilo synchronizovat ({exc}).[/yellow]"
                )
            else:
                raise

    def _tool_peer_query(self, target: str, prompt: str) -> str:
        if not self.coop_enabled:
            raise RuntimeError("Cooperation is disabled (/coop off)")
        profile = resolve_vm_target(target)
        if profile.vmid == self.transport.vmid:
            raise RuntimeError(
                f"ask_vm: cíl '{target}' je právě aktivní VM {profile.vmid}; "
                "dotaz sám na sebe by zablokoval sériovou linku"
            )
        res = self.query_peer_vm(
            profile.vmid,
            prompt,
            stream_to_console=False,
            allow_peer_tools=(profile.vmid == 253),
            max_peer_tool_steps=3,
        )
        return res.answer

    def switch_vm(self, vmid: int, quiet: bool = False) -> None:
        """Switch active transport to `vmid`, refresh metadata, and sync system prompt."""
        self.transport = self._clone_transport_for_vm(vmid)
        self.ctx_used = 0
        self.tools_primed = False
        self._sync_profile_metadata()
        self._apply_tool_result_limit()
        try:
            self.vm_status_str = self.transport.vm_status()
        except Exception as exc:
            self.vm_status_str = f"unreachable ({exc})"
        self._ensure_system_prompt_synced(warn_on_error=True)
        if not quiet:
            profile = get_vm_profile(vmid)
            role_txt = f", role={profile.role}" if profile else ""
            self.console.print(
                f"[green]Přepnuto na VM {vmid} ({self.model_label}{role_txt}) · {self.vm_status_str}[/green]"
            )

    def _stream_peer_line(
        self,
        peer_transport: SerialTransport,
        vmid: int,
        prompt: str,
        line: str,
    ) -> TurnResult:
        """Stream one serial line to a peer VM, render output, and record history."""
        renderer = AppendOnlyStreamRenderer(self.console, raw_mode=self.raw_mode)
        result = peer_transport.send_line(line, on_chunk=renderer.feed)
        renderer.finish(result.answer)

        final_display = expand_shortcodes(result.answer)
        think_txt, ans_txt, _ = split_think_and_answer(final_display)
        pure_tool_only = not think_txt and is_pure_tool_call_text(ans_txt)
        if self.auto_render and not self.raw_mode and (think_txt or ans_txt) and not pure_tool_only:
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

        self.last_think = think_txt
        self.last_answer = ans_txt or final_display
        self.last_stats = result.stats
        self.last_latency_s = result.elapsed_s
        self.history_turns.append(
            {
                "vmid": vmid,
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

    def _run_peer_tool_loop(
        self,
        peer_transport: SerialTransport,
        vmid: int,
        initial_result: TurnResult,
        *,
        stream_to_console: bool,
        max_peer_tool_steps: int,
    ) -> TurnResult:
        """Execute a bounded scratch-sandboxed tool loop for a peer VM."""
        result = initial_result
        steps = 0
        while steps < max_peer_tool_steps:
            tool_calls = parse_tool_calls(result.answer, allowed_names=None)
            if not tool_calls:
                break
            steps += 1
            call = tool_calls[0]
            self._print_tool_call(call)

            if call.name not in PEER_ALLOWED_TOOLS:
                tr = ToolResult(
                    name=call.name,
                    ok=False,
                    output=f"Tool '{call.name}' is not allowed in peer mode",
                )
            elif call.name == "write_file" and not self.tool_executor.is_in_scratch(
                str(call.arguments.get("path", ""))
            ):
                tr = ToolResult(
                    name=call.name,
                    ok=False,
                    output="Refused: peer writes allowed only inside scratch/",
                )
            elif call.name == "read_file" and self.tool_executor.needs_confirmation(call):
                tr = ToolResult(
                    name=call.name,
                    ok=False,
                    output="Refused: peer reads allowed only inside workspace and scratch/",
                )
            elif (
                call.name == "run_pytest"
                and not self._tool_is_approved(call.name)
                and not self._trio_pytest_preapproved(call)
                and not self._confirm_tool_call(call, confirm_tool_fn=self._active_confirm_fn)
            ):
                tr = ToolResult(name=call.name, ok=False, output="Denied by user")
            else:
                tr = self.tool_executor.execute(call)
                if tr.ok and call.name == "write_file":
                    raw_path = str(call.arguments.get("path", "")).strip()
                    if raw_path and self.tool_executor.is_in_scratch(raw_path):
                        written_path = self.tool_executor.resolve_path(raw_path)
                        self.console.print(f"[dim]📄 {file_link_markup(written_path)}[/dim]")

            self._print_tool_result(tr)
            followup_prompt = self._tool_line(tr)
            followup_line, _, _ = prepare_serial_line(followup_prompt)
            if stream_to_console:
                result = self._stream_peer_line(peer_transport, vmid, followup_prompt, followup_line)
            else:
                result = peer_transport.send_line(followup_line)
        return result

    def query_peer_vm(
        self,
        vmid: int,
        prompt: str,
        *,
        stream_to_console: bool = True,
        allow_peer_tools: bool = False,
        max_peer_tool_steps: int = 3,
    ) -> TurnResult:
        """Send one prompt to a peer VM without changing the active REPL VM."""
        peer_transport = self._clone_transport_for_vm(vmid)
        profile = get_vm_profile(vmid)
        model_name = profile.model if profile else f"VM {vmid}"
        self._ensure_system_prompt_synced(transport=peer_transport, warn_on_error=True)

        expanded = expand_shortcodes(prompt)
        line, was_multiline, was_truncated = prepare_serial_line(expanded)
        if not line.strip():
            return TurnResult(answer="", raw_text="", stats=None, elapsed_s=0.0)

        short_tag = get_vm_short_tag(vmid)
        self.console.print(
            f"[bold cyan]🤖 {self.transport.vmid} → {vmid} ({short_tag}) · [VM {vmid} · {model_name}][/bold cyan]"
        )

        if not stream_to_console:
            result = peer_transport.send_line(line)
            if allow_peer_tools and max_peer_tool_steps > 0:
                result = self._run_peer_tool_loop(
                    peer_transport,
                    vmid,
                    result,
                    stream_to_console=False,
                    max_peer_tool_steps=max_peer_tool_steps,
                )
            return result

        if was_multiline:
            self.console.print(
                "[dim]Pozn.: víceřádkový prompt byl sloučen mezerami pro jednořádkovou sériovou konzoli.[/dim]"
            )
        if was_truncated:
            self.console.print(
                f"[yellow]Varování: prompt překročil {SERIAL_MAX_BYTES} B limit a byl bezpečně zkrácen na hranici UTF-8 znaku.[/yellow]"
            )

        result = self._stream_peer_line(peer_transport, vmid, prompt, line)
        if allow_peer_tools and max_peer_tool_steps > 0:
            result = self._run_peer_tool_loop(
                peer_transport,
                vmid,
                result,
                stream_to_console=True,
                max_peer_tool_steps=max_peer_tool_steps,
            )
        return result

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
        pure_tool_only = not think_txt and is_pure_tool_call_text(ans_txt)

        if self.auto_render and not self.raw_mode and (think_txt or ans_txt) and not pure_tool_only:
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
                Text(strip_control_chars(result.output)),
                title=heading,
                title_align="left",
                border_style=border,
                padding=(0, 1),
            )
        )

    def _tool_is_approved(self, name: str) -> bool:
        return self.auto_approve or name in self.session_approved

    def _trio_pytest_preapproved(self, call: ToolCall) -> bool:
        """`/trio` and `--trio` are user-invoked: run_pytest inside scratch needs no prompt."""
        if not self._trio_active or call.name != "run_pytest":
            return False
        try:
            raw = call.arguments.get("path", ".")
            target = self.tool_executor.pytest_target(raw if isinstance(raw, str) else ".")
            return target.is_relative_to(self.tool_executor.scratch_root)
        except (OSError, ValueError):
            return False

    def _confirm_label(self, call: ToolCall) -> str:
        """Name shown in the confirmation prompt; for run_pytest includes the real target."""
        if call.name == "run_pytest":
            try:
                raw = call.arguments.get("path", ".")
                target = self.tool_executor.pytest_target(raw if isinstance(raw, str) else ".")
                return f"{call.name} [cíl: {target}]"
            except (OSError, ValueError):
                pass
        return call.name

    def _confirm_tool_call(self, call: ToolCall, confirm_tool_fn=None) -> bool:
        if confirm_tool_fn is not None:
            answer = str(confirm_tool_fn(call))
        else:
            try:
                answer = input(
                    f"Spustit {self._confirm_label(call)}? [y/N/a = vždy pro {call.name}]: "
                )
            except EOFError:
                return False  # no stdin (--once, pipes): treat as "no"
        choice = answer.strip().lower()
        if choice in {"a", "always"}:
            self.session_approved.add(call.name)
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
            self.session_approved.clear()
            self.console.print("[cyan]Lokální nástroje: vyžadovat potvrzení pro mutující akce.[/cyan]")
            return
        if sub == "bytes" or sub.startswith("bytes "):
            value = sub[5:].strip()
            if value == "auto":
                self.tool_result_bytes_override = None
            elif value.isdigit():
                self.tool_result_bytes_override = clamp_tool_result_bytes(int(value))
            elif value:
                self.console.print(
                    f"[yellow]Použití: /tools bytes [N|auto] (N = {TOOL_RESULT_BYTES_MIN}"
                    f"–{TOOL_RESULT_BYTES_MAX})[/yellow]"
                )
                return
            self._apply_tool_result_limit()
            source = "ručně" if self.tool_result_bytes_override is not None else "podle VM"
            self.console.print(
                f"[cyan]Limit výstupu nástroje: {self.tool_executor.max_result_bytes} B ({source}).[/cyan]"
            )
            return
        if sub in {"", "list"}:
            state = "OFF" if not self.tools_enabled else ("AUTO" if self.auto_approve else "ASK")
            self.console.print(
                f"[cyan]Tools: {state}[/cyan] · primed={self.tools_primed} · cwd={self.tool_executor.cwd}"
                f" · výstup≤{self.tool_executor.max_result_bytes} B"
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
        self.console.print("[yellow]Použití: /tools [on|off|auto|ask|list|bytes [N|auto]][/yellow]")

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
        self.cwd = target
        self.tool_executor.cwd = target
        self.scratch = ScratchManager(self.cwd / "scratch")
        self.tool_executor.scratch_root = self.scratch.root
        self.console.print(f"[green]CWD nastaven na: {target}[/green]")

    def _handle_scratch_command(self, arg: str) -> None:
        parts = arg.strip().split(maxsplit=1)
        sub = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""
        if sub in {"", "list"}:
            runs = self.scratch.list_runs()
            if not runs:
                self.console.print(f"[dim]Scratch je prázdný ({self.scratch.root}).[/dim]")
                return
            table = Table(title="Scratch běhy", border_style="cyan", show_lines=False)
            table.add_column("Adresář", style="cyan")
            table.add_column("Cesta", style="dim")
            for run_dir in runs:
                table.add_row(run_dir.name, file_link_markup(run_dir))
            self.console.print(table)
            return
        if sub == "path":
            self.console.print(
                f"[cyan]Scratch:[/cyan] {self.scratch.root} ({file_link_markup(self.scratch.root, label='otevřít')})"
            )
            return
        if sub == "clean":
            keep_notes = "all" not in rest.lower().split()
            removed = self.scratch.clean(keep_notes=keep_notes)
            scope = "včetně notes.md" if not keep_notes else "notes.md zachovány"
            self.console.print(f"[green]Scratch vyčištěn: odstraněno {removed} položek ({scope}).[/green]")
            return
        self.console.print("[yellow]Použití: /scratch [list|path|clean [all]][/yellow]")

    def _handle_notes_command(self, arg: str) -> None:
        parts = arg.strip().split(maxsplit=1)
        sub = parts[0].lower() if parts else "show"
        rest = parts[1].strip() if len(parts) > 1 else ""
        if sub in {"", "show"}:
            content = self.scratch.read_notes()
            if not content.strip():
                self.console.print("[dim]Poznámky (notes.md) jsou zatím prázdné.[/dim]")
                return
            self.console.print(
                Panel(
                    Text(content.rstrip()),
                    title=f"📝 notes.md ({file_link_markup(self.scratch.notes_path, label='soubor')})",
                    title_align="left",
                    border_style="cyan",
                    padding=(0, 1),
                )
            )
            return
        if sub == "add":
            if not rest:
                self.console.print("[yellow]Použití: /notes add <text>[/yellow]")
                return
            notes_path = self.scratch.append_note(rest)
            self.console.print(
                f"[green]Poznámka uložena:[/green] {file_link_markup(notes_path)}"
            )
            return
        if sub == "clear":
            self.scratch.clear_notes()
            self.console.print("[yellow]Poznámky (notes.md) vymazány.[/yellow]")
            return
        self.console.print("[yellow]Použití: /notes [show|add <text>|clear][/yellow]")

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
            self.send_and_render(self._tool_line(res))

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

    def _handle_system_command(self, arg: str) -> None:
        sub = arg.strip()
        lower = sub.lower()
        if not sub:
            if self.system_prompt == SYSTEM_PROMPT_AUTO:
                effective = get_default_system_prompt(self.transport.vmid)
                self.console.print(
                    f"[cyan]System prompt:[/cyan] role-based defaults (VM {self.transport.vmid}: {effective})"
                )
            elif self.system_prompt:
                self.console.print(f"[cyan]System prompt:[/cyan] {self.system_prompt}")
            else:
                self.console.print("[dim]System prompt je vypnutý.[/dim]")
            return
        if lower == "default":
            self.system_prompt = SYSTEM_PROMPT_AUTO
            self._system_synced_vmids.clear()
            self._ensure_system_prompt_synced(force=True, warn_on_error=True)
            self.console.print("[green]System prompt nastaven na výchozí (role-based defaults).[/green]")
            return
        if lower in {"off", "none", "clear"}:
            self.system_prompt = ""
            self._system_synced_vmids.clear()
            self._ensure_system_prompt_synced(force=True, warn_on_error=True)
            self.console.print("[yellow]System prompt vypnut (/system off).[/yellow]")
            return
        self.system_prompt = sub
        self._system_synced_vmids.clear()
        self._ensure_system_prompt_synced(force=True, warn_on_error=True)
        self.console.print("[green]System prompt aktualizován.[/green]")

    def _handle_vm_command(self, arg: str) -> None:
        sub = arg.strip()
        if not sub or sub.lower() == "list":
            proxmox_vms: dict[int, dict[str, object]] = {}
            proxmox_ok = False
            try:
                proxmox_vms = self.proxmox.list_vms()
                proxmox_ok = True
            except Exception:
                proxmox_ok = False

            table = Table(title="AIOS VM Registr", border_style="cyan", show_lines=False)
            table.add_column("Akt.", justify="center", no_wrap=True)
            table.add_column("VMID", style="bold cyan", no_wrap=True)
            table.add_column("Aliasy", style="magenta")
            table.add_column("Model", style="white")
            table.add_column("Role", style="green", no_wrap=True)
            table.add_column("Skupina", style="dim", no_wrap=True)
            table.add_column("RAM (~GB)", justify="right", no_wrap=True)
            table.add_column("Proxmox", no_wrap=True)

            for profile in list_vm_profiles():
                active = "*" if profile.vmid == self.transport.vmid else ""
                if proxmox_ok:
                    vm_info = proxmox_vms.get(profile.vmid)
                    status_lbl = str(vm_info["status"]) if vm_info else "missing"
                else:
                    status_lbl = "unknown"
                table.add_row(
                    active,
                    str(profile.vmid),
                    ", ".join(profile.aliases),
                    profile.model,
                    profile.role,
                    profile.mode_group,
                    f"{profile.approx_ram_gb:.1f}",
                    status_lbl,
                )
            self.console.print(table)
            return

        try:
            profile = resolve_vm_target(sub)
        except ValueError:
            self.console.print(
                f"[red]Neznámá VM '{sub}'. Použij /vm list nebo ID/alias (250/small, 252/chat, 253/coder, 254/next, 255/superman).[/red]"
            )
            return
        self.switch_vm(profile.vmid)

    def _handle_coop_command(self, arg: str) -> None:
        sub = arg.strip().lower()
        if sub == "on":
            self.coop_enabled = True
            self.tools_primed = False
            self.console.print("[green]Inter-VM spolupráce (/coop) zapnuta.[/green]")
            return
        if sub == "off":
            self.coop_enabled = False
            self.tools_primed = False
            self.console.print("[yellow]Inter-VM spolupráce (/coop) vypnuta.[/yellow]")
            return
        if sub in {"", "status"}:
            state = "ON" if self.coop_enabled else "OFF"
            self.console.print(
                f"[cyan]Coop: {state}[/cyan] · cíle: small(250), chat(252), coder(253), next(254), superman(255)"
            )
            return
        self.console.print("[yellow]Použití: /coop [on|off|status][/yellow]")

    def _handle_delegate_command(self, cmd: str, arg: str) -> None:
        parts = arg.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            self.console.print(
                "[yellow]Použití: /delegate <target> <úkol> (nebo /delegate! pro předání výsledku aktivní VM)[/yellow]"
            )
            return
        target_spec, task = parts[0], parts[1].strip()
        try:
            profile = resolve_vm_target(target_spec)
        except ValueError:
            self.console.print(f"[red]Neznámá cílová VM: {target_spec}[/red]")
            return
        res = self.query_peer_vm(profile.vmid, task, stream_to_console=True)
        if cmd == "/delegate!":
            tool_res = ToolResult(
                name="ask_vm",
                ok=True,
                output=f"[VM {profile.vmid} · {profile.model}] {res.answer}",
            )
            self.send_and_render(self._tool_line(tool_res))

    def _handle_review_command(self, arg: str) -> None:
        if not self.last_answer:
            self.console.print("[yellow]Zatím není žádná odpověď ke kontrole.[/yellow]")
            return
        target_spec = arg.strip() or ("next" if self.transport.vmid != 254 else "chat")
        try:
            profile = resolve_vm_target(target_spec)
        except ValueError:
            self.console.print(f"[red]Neznámá cílová VM pro review: {target_spec}[/red]")
            return
        blocks = extract_code_blocks(self.last_answer)
        payload = "\n\n".join(code for _, code in blocks) if blocks else self.last_answer
        review_prompt = (
            "Review this concisely for bugs, edge cases, and improvements: "
            + payload
        )
        self.query_peer_vm(profile.vmid, review_prompt, stream_to_console=True)

    def switch_mode(self, mode: str) -> bool:
        """Query or switch Proxmox VM mode (`status`, `trio`, `superman`)."""
        sub = mode.strip().lower() or "status"
        if sub not in {"status", "trio", "superman"}:
            self.console.print("[yellow]Použití: /mode [status|trio|superman][/yellow]")
            return False

        vms = self.proxmox.list_vms()
        if sub == "status":
            try:
                free_gb = self.proxmox.host_free_mem_gb()
                free_str = f"{free_gb:.1f} GiB"
            except Exception as exc:
                free_str = f"unknown ({exc})"

            table = Table(title=f"Proxmox Mode Status (free RAM: {free_str})", border_style="cyan")
            table.add_column("VMID", style="bold cyan", no_wrap=True)
            table.add_column("Název", style="white")
            table.add_column("Skupina", style="magenta", no_wrap=True)
            table.add_column("~RAM", justify="right", no_wrap=True)
            table.add_column("Stav", no_wrap=True)
            for profile in list_vm_profiles():
                info = vms.get(profile.vmid)
                st = str(info["status"]) if info else "missing"
                table.add_row(
                    str(profile.vmid),
                    profile.name,
                    profile.mode_group,
                    f"{profile.approx_ram_gb:.1f} GB",
                    st,
                )
            self.console.print(table)
            return True

        if sub == "superman":
            if 255 not in vms:
                self.console.print(
                    f"[red]VM 255 (asm-llm-235b-superman) není na hostu {self.transport.host} nasazena.[/red]\n"
                    f"[yellow]Spusť na Proxmox hostu skript scripts/deploy_superman_235b.sh "
                    f"(např.: ssh {self.transport.user}@{self.transport.host} 'bash -s' < scripts/deploy_superman_235b.sh).[/yellow]"
                )
                return False
            for vid in (250, 252, 253, 254):
                info = vms.get(vid)
                if info and str(info.get("status", "")).lower() == "running":
                    self.console.print(f"[dim]Zastavuji VM {vid}...[/dim]")
                    self.proxmox.stop_vm(vid)
            if str(vms[255].get("status", "")).lower() != "running":
                self.console.print("[cyan]Spouštím VM 255 (Superman 235B)...[/cyan]")
                self.proxmox.start_vm(255)
            self.switch_vm(255)
            return True

        # sub == "trio"
        info_255 = vms.get(255)
        if info_255 and str(info_255.get("status", "")).lower() == "running":
            self.console.print("[dim]Zastavuji VM 255 (Superman)...[/dim]")
            self.proxmox.stop_vm(255)

        trio_present = [vid for vid in (252, 253, 254) if vid in vms]
        if not trio_present:
            self.console.print(
                "[red]Žádná Trio VM (252, 253, 254) není na Proxmox hostu nalezena.[/red]"
            )
            return False

        for vid in trio_present:
            if str(vms[vid].get("status", "")).lower() != "running":
                self.console.print(f"[cyan]Spouštím VM {vid}...[/cyan]")
                self.proxmox.start_vm(vid)

        target_vm = 252 if 252 in trio_present else trio_present[0]
        self.switch_vm(target_vm)
        return True

    def _handle_mode_command(self, arg: str) -> None:
        try:
            self.switch_mode(arg)
        except Exception as exc:
            self.console.print(f"[red]Chyba /mode: {exc}[/red]")

    def _allowed_tool_names(self) -> set[str]:
        if self.coop_enabled:
            return set(TOOL_SPECS.keys())
        return {name for name in TOOL_SPECS if name not in {"ask_vm", "ask_coder"}}

    def _run_tool_loop(
        self,
        result: TurnResult,
        ans_txt: str,
        confirm_tool_fn=None,
    ) -> tuple[TurnResult, str, list[tuple[ToolCall, ToolResult]]]:
        """Execute up to `self.max_tool_steps` tool calls emitted by the model."""
        attempt_tools: list[tuple[ToolCall, ToolResult]] = []
        self._active_confirm_fn = confirm_tool_fn
        try:
            return self._run_tool_loop_inner(result, ans_txt, confirm_tool_fn, attempt_tools)
        finally:
            self._active_confirm_fn = None

    def _run_tool_loop_inner(
        self,
        result: TurnResult,
        ans_txt: str,
        confirm_tool_fn,
        attempt_tools: list[tuple[ToolCall, ToolResult]],
    ) -> tuple[TurnResult, str, list[tuple[ToolCall, ToolResult]]]:
        allowed = self._allowed_tool_names()
        tool_calls = parse_tool_calls(ans_txt, allowed_names=allowed)
        steps = 0
        while tool_calls and steps < self.max_tool_steps:
            steps += 1
            call = tool_calls[0]
            self._print_tool_call(call)

            if (
                not self._tool_is_approved(call.name)
                and self.tool_executor.needs_confirmation(call)
            ):
                if self._confirm_tool_call(call, confirm_tool_fn=confirm_tool_fn):
                    res = self.tool_executor.execute(call)
                else:
                    res = ToolResult(name=call.name, ok=False, output="Denied by user")
            else:
                res = self.tool_executor.execute(call)

            attempt_tools.append((call, res))
            self._print_tool_result(res)
            if res.ok and call.name == "write_file":
                raw_path = str(call.arguments.get("path", "")).strip()
                if raw_path and self.tool_executor.is_in_scratch(raw_path):
                    written_path = self.tool_executor.resolve_path(raw_path)
                    self.console.print(f"[dim]📄 {file_link_markup(written_path)}[/dim]")
            followup_prompt = self._tool_line(res)
            followup_line, _, _ = prepare_serial_line(followup_prompt)
            result, ans_txt, _ = self._stream_turn(
                followup_line,
                history_prompt=followup_prompt,
            )
            tool_calls = parse_tool_calls(ans_txt, allowed_names=allowed)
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
        if cmd_token != "/halt":
            self._ensure_system_prompt_synced(warn_on_error=True)

        if not (self.tools_enabled and not is_remote_cmd and self.workflow_mode != "off"):
            will_prime = self.tools_enabled and not self.tools_primed and not is_remote_cmd
            primer = build_tool_primer(include_coop=self.coop_enabled)
            wire_source = f"{primer} User: {expanded}" if will_prime else expanded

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
                    f"[yellow]Varování: prompt překročil {SERIAL_MAX_BYTES} B limit a byl bezpečně zkrácen na hranici UTF-8 znaku.[/yellow]"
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
                self._system_synced_vmids.discard(self.transport.vmid)
                self._ensure_system_prompt_synced(force=True, warn_on_error=True)
            elif cmd == "/bench":
                self.tools_primed = False

            if self.tools_enabled and not is_remote_cmd:
                result, _, _ = self._run_tool_loop(
                    result, ans_txt, confirm_tool_fn=confirm_tool_fn
                )

            return result

        self.last_prompt = prompt
        self.prompt_history.append(prompt)

        hints = detect_task_hints(
            expanded,
            self.tool_executor.cwd,
            coop_enabled=self.coop_enabled,
        )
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
            primer = build_tool_primer(include_coop=self.coop_enabled)
            wire_source = (
                f"{primer} User: {next_body}" if will_prime else next_body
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
                        f"[yellow]Varování: prompt překročil {SERIAL_MAX_BYTES} B limit a byl bezpečně zkrácen na hranici UTF-8 znaku.[/yellow]"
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
                    self._system_synced_vmids.discard(self.transport.vmid)
                    self._ensure_system_prompt_synced(force=True, warn_on_error=True)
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

        if cmd == "/system":
            self._handle_system_command(arg)
            return True

        if cmd == "/vm":
            self._handle_vm_command(arg)
            return True

        if cmd == "/coop":
            self._handle_coop_command(arg)
            return True

        if cmd in {"/delegate", "/delegate!"}:
            self._handle_delegate_command(cmd, arg)
            return True

        if cmd == "/review":
            self._handle_review_command(arg)
            return True

        if cmd == "/mode":
            self._handle_mode_command(arg)
            return True

        if cmd == "/trio":
            if not arg:
                self.console.print("[yellow]Použití: /trio <úkol>[/yellow]")
            else:
                self.run_trio(arg)
            return True

        if stripped.startswith("@"):
            target_token = parts[0][1:]
            if not target_token:
                self.console.print("[yellow]Použití: @<vm|alias> <prompt>[/yellow]")
                return True
            try:
                profile = resolve_vm_target(target_token)
            except ValueError:
                self.console.print(
                    f"[red]Neznámá cílová VM '@{target_token}'. Dostupné: small/250, chat/252, coder/253, next/254, superman/255.[/red]"
                )
                return True
            if not arg:
                self.console.print(f"[yellow]Použití: @{target_token} <prompt>[/yellow]")
                return True
            self.query_peer_vm(profile.vmid, arg, stream_to_console=True)
            return True

        if cmd == "/cwd":
            self._handle_cwd_command(arg)
            return True

        if cmd == "/scratch":
            self._handle_scratch_command(arg)
            return True

        if cmd == "/notes":
            self._handle_notes_command(arg)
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
            f"{byte_len} B/{SERIAL_MAX_BYTES} | {hint}"
        )
        left_html = (
            f" <b>VM {html.escape(str(self.transport.vmid))}@{html.escape(self.transport.host)}</b> | "
            f"ctx {self.ctx_used}/{self.ctx_max} | "
            f"{mode_think} | {mode_view} | {mode_tools} | {mode_wf} | "
            f"{byte_len} B/{SERIAL_MAX_BYTES} | {html.escape(hint)}"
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

    def run_trio(self, task: str) -> TrioRunResult:
        """Run the deterministic spec -> code -> pytest -> review pipeline for `task`."""
        # Both `/trio` and `--trio` (run_trio_once) enter here: user-invoked, never prompt.
        previous = self._trio_active
        self._trio_active = True
        try:
            return TrioPipeline(self).run(task)
        finally:
            self._trio_active = previous

    def run_trio_once(self, task: str) -> int:
        """Non-interactive `--trio`: return 0 when the final pytest passed, else 1."""
        try:
            self._apply_initial_sampling()
            return 0 if self.run_trio(task).passed else 1
        except Exception as exc:
            self.console.print(f"[red]Chyba: {exc}[/red]")
            return 1

    def run_once(self, prompt: str) -> int:
        """Run a single prompt non-interactively and exit."""
        try:
            self._apply_initial_sampling()
            self._ensure_system_prompt_synced(warn_on_error=True)
            self.send_and_render(prompt)
            return 0
        except Exception as exc:
            self.console.print(f"[red]Chyba: {exc}[/red]")
            return 1

    def run_repl(self) -> int:
        """Start interactive prompt_toolkit REPL loop."""
        self._apply_initial_sampling()
        self._ensure_system_prompt_synced(warn_on_error=True)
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
            except KeyboardInterrupt:
                self.console.print("[yellow]Přerušeno (Ctrl+C) – návrat na prompt.[/yellow]")
                continue
            except Exception as exc:
                self.console.print(f"[red]Chyba komunikace: {exc}[/red]")
                continue

            if not should_continue:
                return 0
