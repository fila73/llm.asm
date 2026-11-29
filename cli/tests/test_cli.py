"""Unit tests for aios_cli."""

from __future__ import annotations

import json
import re
import threading
from io import StringIO
from pathlib import Path

import pytest
from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import BufferControl
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from aios_cli.app import AiosReplApp, SlashAndEmojiCompleter, build_key_bindings
from aios_cli.emoji_utils import EMOJI_MAP, expand_shortcodes, search_emojis
from aios_cli.markdown_view import (
    AppendOnlyStreamRenderer,
    extract_code_blocks,
    render_turn_group,
    split_think_and_answer,
)
from aios_cli.transport import (
    MockTransport,
    TurnStats,
    clean_serial_output,
    parse_stats_lines,
    prepare_serial_line,
)


def _run_ptk_sequence(sequence: str, submit_with_enter: bool = True) -> str:
    """Drive a real prompt_toolkit Application over a pipe input and return accepted text."""
    submit_ref = [submit_with_enter]
    kb = build_key_bindings(submit_ref)
    result_holder: list[str] = []

    with create_pipe_input() as inp:
        app: Application[str]

        def _accept(buf: Buffer) -> bool:
            result_holder.append(buf.text)
            app.exit(result=buf.text)
            return True

        buf = Buffer(multiline=True, accept_handler=_accept)
        app = Application(
            layout=Layout(Window(BufferControl(buffer=buf))),
            key_bindings=kb,
            input=inp,
            output=DummyOutput(),
        )

        timer = threading.Timer(2.0, lambda: app.exit(result="__TIMEOUT__"))
        timer.start()
        try:
            inp.send_text(sequence)
            out = app.run()
        finally:
            timer.cancel()

    return result_holder[0] if result_holder else out


def test_keybindings_shift_enter_inserts_newline() -> None:
    out = _run_ptk_sequence("hello\x1b[13;2uworld\r")
    assert out == "hello\nworld"


def test_keybindings_xterm_shift_enter_inserts_newline() -> None:
    out = _run_ptk_sequence("foo\x1b[27;2;13~bar\r")
    assert out == "foo\nbar"


def test_keybindings_ctrl_j_inserts_newline() -> None:
    out = _run_ptk_sequence("line1\nline2\r")
    assert out == "line1\nline2"


def test_keybindings_arrow_navigation_and_midline_edit() -> None:
    # Type "abcd\nefgh", move Up (to "abcd|" col 4), Left x2 (to "ab|cd"), insert "X" -> "abXcd",
    # move Down (to "efg|h"), Right (to "efgh|"), insert "Y", then Enter to submit.
    seq = "abcd\nefgh\x1b[A\x1b[D\x1b[DX\x1b[B\x1b[CY\r"
    out = _run_ptk_sequence(seq)
    assert out == "abXcd\nefghY"


def test_keybindings_multiline_toggle_mode() -> None:
    # When submit_with_enter=False: Enter inserts newline, Alt+Enter submits.
    out = _run_ptk_sequence("first\rsecond\x1b\r", submit_with_enter=False)
    assert out == "first\nsecond"


def test_emoji_map_and_expand_shortcodes() -> None:
    assert len(EMOJI_MAP) >= 75
    assert expand_shortcodes("Ahoj :cz: :rocket: :brain:") == "Ahoj 🇨🇿 🚀 🧠"
    # Must leave URLs, C++ namespaces, timestamps, and unknown :shortcodes: untouched.
    untouched = "https://example.com:8080 std::vector 23:45:00 :unknown_code_xyz:"
    assert expand_shortcodes(untouched) == untouched


def test_search_emojis() -> None:
    all_items = search_emojis()
    assert len(all_items) == len(EMOJI_MAP)
    roc = dict(search_emojis("rock"))
    assert "rocket" in roc
    assert roc["rocket"] == "🚀"


def test_split_think_and_answer() -> None:
    assert split_think_and_answer("Plain answer") == ("", "Plain answer", False)

    think, ans, is_thinking = split_think_and_answer("<think>step 1\nstep 2</think>\nFinal answer")
    assert think == "step 1\nstep 2"
    assert ans == "Final answer"
    assert is_thinking is False

    think_s, ans_s, is_thinking_s = split_think_and_answer("<think>streaming thought...")
    assert think_s == "streaming thought..."
    assert ans_s == ""
    assert is_thinking_s is True


def test_extract_code_blocks() -> None:
    md = (
        "Here is Python:\n"
        "```python\n"
        "print('hi')\n"
        "```\n"
        "And plain:\n"
        "```\n"
        "raw line\n"
        "```\n"
    )
    blocks = extract_code_blocks(md)
    assert blocks == [("python", "print('hi')"), ("", "raw line")]

    truncated = "Intro:\n```python\ndef foo():\n    return 42"
    assert extract_code_blocks(truncated) == [("python", "def foo():\n    return 42")]


def test_prepare_serial_line_multiline_and_control_chars() -> None:
    line, was_multi, was_trunc = prepare_serial_line("line1\r\nline2\t\x07\x00line3")
    assert line == "line1 line2line3"
    assert was_multi is True
    assert was_trunc is False


def test_prepare_serial_line_utf8_truncation_boundary() -> None:
    # Mix of 2-byte Czech chars and 4-byte emoji exceeding 1023 bytes.
    payload = ("Příliš žluťoučký kůň 🚀 " * 60).strip()
    assert len(payload.encode("utf-8")) > 1023
    line, was_multi, was_trunc = prepare_serial_line(payload, max_bytes=1023)
    assert was_multi is False
    assert was_trunc is True
    encoded = line.encode("utf-8")
    assert len(encoded) <= 1023
    # Ensure valid UTF-8 roundtrip with no replacement chars.
    assert encoded.decode("utf-8") == line


def test_parse_stats_lines_and_clean_serial_output() -> None:
    raw = (
        "Explain CPU cache\r\n"
        "A CPU cache is fast SRAM.\n"
        "[asm-llm-os] prefill: 24 tok in 1234.56 ms (19.44 tok/s)\n"
        "[asm-llm-os] decode : 42 tok in 3456.78 ms (11.86 tok/s, cores=6) ctx=66/2048\n"
        "\nasm-llm> "
    )
    answer, stats = clean_serial_output(raw, "Explain CPU cache")
    assert answer == "A CPU cache is fast SRAM."
    assert stats == TurnStats(
        prefill_tok=24,
        prefill_ms=1234.56,
        prefill_tps=19.44,
        decode_tok=42,
        decode_ms=3456.78,
        decode_tps=11.86,
        cores=6,
        ctx_used=66,
        ctx_max=2048,
    )
    assert parse_stats_lines("no telemetry here") is None


def test_slash_and_emoji_completer() -> None:
    completer = SlashAndEmojiCompleter()
    event = CompleteEvent()

    slash_comps = list(completer.get_completions(Document("/co"), event))
    assert any(c.text == "/copy" for c in slash_comps)

    emoji_comps = list(completer.get_completions(Document("hello :roc"), event))
    assert len(emoji_comps) == 1
    assert emoji_comps[0].text == ":rocket:"
    assert emoji_comps[0].start_position == -4

    mid_comps = list(completer.get_completions(Document("/file some/pa"), event))
    assert mid_comps == []


def test_render_turn_group_output() -> None:
    stats = TurnStats(prefill_tok=10, prefill_tps=20.0, decode_tok=15, decode_tps=12.0, cores=6, ctx_used=25, ctx_max=2048)
    group = render_turn_group("thinking...", "**bold**", False, False, stats, 1.5)
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    console.print(group)
    rendered = buf.getvalue()
    assert "Thinking" in rendered
    assert "bold" in rendered
    assert "ctx 25/2048" in rendered


def test_repl_app_commands_and_mock_transport(tmp_path: Path) -> None:
    transport = MockTransport()
    app = AiosReplApp(
        transport=transport,
        no_color=True,
        history_path=tmp_path / "hist",
        tools_enabled=False,
    )
    app.console = Console(file=StringIO(), no_color=True, width=100)

    assert app.run_once("ahoj :rocket:") == 0
    assert transport.sent_lines[-1] == "ahoj 🚀"
    assert app.ctx_used > 0

    assert app.handle_input("/raw") is True
    assert app.raw_mode is True
    assert app.handle_input("/multiline") is True
    assert app.submit_with_enter_ref[0] is False

    md_path = tmp_path / "chat.md"
    json_path = tmp_path / "chat.json"
    assert app.handle_input(f"/save {md_path}") is True
    assert app.handle_input(f"/export {json_path}") is True
    assert md_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(data["turns"]) == 1

    # /halt requires 'y'
    assert app.handle_input("/halt", confirm_fn=lambda: "n") is True
    assert transport.sent_lines[-1] != "/halt"
    assert app.handle_input("/halt", confirm_fn=lambda: "y") is False
    assert transport.sent_lines[-1] == "/halt"


def test_vm_defaults_banner_and_initial_ctx(tmp_path: Path) -> None:
    from io import StringIO
    from rich.console import Console

    t252 = MockTransport(vmid=252)
    buf252 = StringIO()
    app252 = AiosReplApp(transport=t252, no_color=True, history_path=tmp_path / "h252")
    app252.console = Console(file=buf252, no_color=True, width=120)
    app252._print_banner()
    assert app252.ctx_max == 40960
    assert "Qwen3-30B-A3B MoE Q4_0" in buf252.getvalue()
    assert "ctx 0/40960" in app252._bottom_toolbar("").value

    t250 = MockTransport(vmid=250)
    buf250 = StringIO()
    app250 = AiosReplApp(transport=t250, no_color=True, history_path=tmp_path / "h250")
    app250.console = Console(file=buf250, no_color=True, width=120)
    app250._print_banner()
    assert app250.ctx_max == 2048
    assert "Qwen3-0.6B Q8_0" in buf250.getvalue()
    assert "ctx 0/2048" in app250._bottom_toolbar("").value


def test_append_only_stream_renderer_think_code_and_chunks() -> None:
    full_text = (
        "<think>step 1\nstep 2</think>\n"
        "Ahoj :rocket:!\n"
        "```python\n"
        "print(':rocket:')\n"
        "```\n"
        "Hotovo :check:"
    )
    chunks = [
        "",
        "<t",
        "<thi",
        "<think>step 1\nstep ",
        "<think>step 1\nstep 2</thi",
        "<think>step 1\nstep 2</think>\nAhoj :roc",
        "<think>step 1\nstep 2</think>\nAhoj :rocket:!\n``",
        "<think>step 1\nstep 2</think>\nAhoj :rocket:!\n```py",
        "<think>step 1\nstep 2</think>\nAhoj :rocket:!\n```python\nprint(':roc",
        "<think>step 1\nstep 2</think>\nAhoj :rocket:!\n```python\nprint(':rocket:')\n``",
        "<think>step 1\nstep 2</think>\nAhoj :rocket:!\n```python\nprint(':rocket:')\n```\nHotovo :che",
        full_text,
    ]

    buf = StringIO()
    console = Console(file=buf, force_terminal=True, no_color=True, width=120)
    renderer = AppendOnlyStreamRenderer(console, raw_mode=False)
    for chunk in chunks:
        renderer.feed(chunk)
    renderer.finish(full_text)

    out = buf.getvalue()
    assert "⏳ Čekám na první token..." in out
    assert "\r\x1b[2K" in out
    plain = re.sub(r"\x1b\[[0-9;]*m", "", out)
    assert "💭 Thinking:" in plain
    assert "step 1\nstep 2" in plain
    assert "Ahoj 🚀!" in plain
    assert "─── python ───" in plain
    assert "print(':rocket:')" in plain
    assert "──────────────" in plain
    assert "Hotovo ✅" in plain
    assert plain.endswith("\n")
    assert "<think>" not in plain
    assert "</think>" not in plain

    # Raw mode emits text verbatim without shortcode expansion or dividers.
    raw_buf = StringIO()
    raw_console = Console(file=raw_buf, force_terminal=False, no_color=True, width=120)
    raw_renderer = AppendOnlyStreamRenderer(raw_console, raw_mode=True)
    raw_renderer.feed("<think>x</think> :rocket:")
    raw_renderer.finish("<think>x</think> :rocket:")
    assert raw_buf.getvalue() == "<think>x</think> :rocket:\n"


def test_render_command_prints_full_markdown(tmp_path: Path) -> None:
    transport = MockTransport()
    transport.canned_responses.append("<think>reasoning steps</think>\n**Bold answer** :rocket:")
    out_buf = StringIO()
    app = AiosReplApp(
        transport=transport,
        no_color=True,
        history_path=tmp_path / "hist",
        tools_enabled=False,
    )
    app.console = Console(file=out_buf, force_terminal=False, no_color=True, width=120)

    assert app.handle_input("/render") is True
    assert "Zatím není žádná odpověď k vykreslení." in out_buf.getvalue()

    out_buf.truncate(0)
    out_buf.seek(0)
    assert app.run_once("test prompt") == 0
    streamed = out_buf.getvalue()
    assert "💭 Thinking:" in streamed
    assert "**Bold answer** 🚀" in streamed

    out_buf.truncate(0)
    out_buf.seek(0)
    assert app.handle_input("/render") is True
    rendered = out_buf.getvalue()
    assert "Thinking" in rendered
    assert "reasoning steps" in rendered
    assert "Bold answer 🚀" in rendered
    assert "**Bold answer**" not in rendered
    assert "ctx " in rendered


def test_copy_code_indexed_from_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copied: list[str] = []
    monkeypatch.setattr("aios_cli.app.copy_to_clipboard", lambda text: copied.append(text) or True)

    out_buf = StringIO()
    app = AiosReplApp(
        transport=MockTransport(),
        no_color=True,
        history_path=tmp_path / "hist",
        tools_enabled=False,
    )
    app.console = Console(file=out_buf, force_terminal=False, no_color=True, width=120)
    app.last_answer = (
        "First:\n```python\nprint(1)\n```\n"
        "Second:\n```bash\necho two\n```\n"
        "Third:\n```json\n{\"ok\": true}\n```\n"
    )

    assert app.handle_input("/copy code") is True
    assert copied[-1] == '{"ok": true}'

    assert app.handle_input("/copy code 0") is True
    assert copied[-1] == '{"ok": true}'

    assert app.handle_input("/copy code 1") is True
    assert copied[-1] == "echo two"

    assert app.handle_input("/copy code 2") is True
    assert copied[-1] == "print(1)"

    count_before = len(copied)
    out_buf.truncate(0)
    out_buf.seek(0)
    assert app.handle_input("/copy code 5") is True
    assert len(copied) == count_before
    assert "neexistuje" in out_buf.getvalue()

    out_buf.truncate(0)
    out_buf.seek(0)
    assert app.handle_input("/copy code abc") is True
    assert len(copied) == count_before
    assert "Použití:" in out_buf.getvalue()


def test_streaming_clean_serial_holds_partial_echo_and_telemetry() -> None:
    from aios_cli.transport import clean_serial_output

    sent = "Napiš krátké haiku"
    raw_frames = [
        "Napiš krá",
        "Napiš krátké haiku\r\n",
        "Napiš krátké haiku\r\nPodzimní dešť\r\n",
        "Napiš krátké haiku\r\nPodzimní dešť\r\nlistí padá.\r\n[asm-llm-os] p",
        "Napiš krátké haiku\r\nPodzimní dešť\r\nlistí padá.\r\n[asm-llm-os] prefill: 10 tok in 100.0 ms (100.00 tok/s)\r\n[asm-llm-os] decod",
        "Napiš krátké haiku\r\nPodzimní dešť\r\nlistí padá.\r\n[asm-llm-os] prefill: 10 tok in 100.0 ms (100.00 tok/s)\r\n[asm-llm-os] decode : 12 tok in 200.0 ms (60.00 tok/s, cores=12) ctx=22/40960\r\nasm-l",
        "Napiš krátké haiku\r\nPodzimní dešť\r\nlistí padá.\r\n[asm-llm-os] prefill: 10 tok in 100.0 ms (100.00 tok/s)\r\n[asm-llm-os] decode : 12 tok in 200.0 ms (60.00 tok/s, cores=12) ctx=22/40960\r\nasm-llm> ",
    ]

    buf = StringIO()
    console = Console(file=buf, force_terminal=False, no_color=True, width=120)
    renderer = AppendOnlyStreamRenderer(console, raw_mode=False)
    for raw in raw_frames:
        clean_so_far, _ = clean_serial_output(raw, sent, streaming=True)
        assert "Napiš" not in clean_so_far
        assert "[asm-llm-os]" not in clean_so_far
        assert "asm-llm>" not in clean_so_far
        renderer.feed(clean_so_far)

    final_ans, stats = clean_serial_output(raw_frames[-1], sent, streaming=False)
    renderer.finish(final_ans)
    assert stats is not None
    assert stats.ctx_max == 40960
    assert buf.getvalue() == "Podzimní dešť\nlistí padá.\n"


def test_bottom_toolbar_right_aligns_cwd_and_truncates(tmp_path: Path) -> None:
    sub = tmp_path / "proj" / "sub"
    sub.mkdir(parents=True)
    app = AiosReplApp(
        transport=MockTransport(vmid=252),
        no_color=True,
        history_path=tmp_path / "hist",
        cwd=sub,
    )

    wide = app._bottom_toolbar("", width=250).value
    plain_wide = re.sub(r"</?b>", "", wide)
    assert len(plain_wide) == 250
    assert plain_wide.endswith(f" {sub} ")
    assert "  " in plain_wide  # padded gap before right-aligned path

    narrow = app._bottom_toolbar("", width=150).value
    plain_narrow = re.sub(r"</?b>", "", narrow)
    assert len(plain_narrow) == 150
    assert "…" in plain_narrow
    assert plain_narrow.rstrip().endswith(sub.name)


def test_copy_code_all_and_save_to_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copied: list[str] = []
    monkeypatch.setattr("aios_cli.app.copy_to_clipboard", lambda text: copied.append(text) or True)

    out_buf = StringIO()
    app = AiosReplApp(
        transport=MockTransport(),
        no_color=True,
        history_path=tmp_path / "hist",
        cwd=tmp_path,
        tools_enabled=False,
    )
    app.console = Console(file=out_buf, force_terminal=False, no_color=True, width=120)
    app.last_answer = (
        "Script:\n```python\nprint('mandel')\n```\n"
        "Run:\n```powershell\npython mandel.py\n```\n"
    )

    assert app.handle_input("/copy code all") is True
    assert copied[-1] == "print('mandel')\n\npython mandel.py"

    assert app.handle_input("/copy code *") is True
    assert copied[-1] == "print('mandel')\n\npython mandel.py"

    assert app.handle_input("/copy code 1 scripts\\mandel.py") is True
    saved_one = tmp_path / "scripts" / "mandel.py"
    assert saved_one.is_file()
    assert saved_one.read_text(encoding="utf-8") == "print('mandel')\n"

    assert app.handle_input('/copy code * "all blocks.txt"') is True
    saved_all = tmp_path / "all blocks.txt"
    assert saved_all.is_file()
    assert saved_all.read_text(encoding="utf-8") == "print('mandel')\n\npython mandel.py\n"


def test_auto_render_default_and_toggle_and_idle_timeout_script(tmp_path: Path) -> None:
    from aios_cli.__main__ import build_parser
    from aios_cli.transport import _build_remote_relay_script

    script = _build_remote_relay_script(252, "aGVsbG8=", timeout=120.0, max_total_timeout=1800.0)
    assert "idle_deadline = time.monotonic() + idle_timeout" in script
    assert "total_deadline = now + max_total_timeout" in script

    parser = build_parser()
    parsed = parser.parse_args(["--mock", "--no-auto-render", "--timeout", "300"])
    assert parsed.no_auto_render is True
    assert parsed.timeout == 300.0

    transport = MockTransport()
    transport.canned_responses = ["**First** :rocket:", "**Second** :rocket:"]
    out_buf = StringIO()
    app = AiosReplApp(
        transport=transport,
        no_color=True,
        history_path=tmp_path / "hist",
        tools_enabled=False,
    )
    app.console = Console(file=out_buf, force_terminal=False, no_color=True, width=120)
    assert app.auto_render is True
    assert "MD+R" in app._bottom_toolbar("", width=180).value

    assert app.run_once("p1") == 0
    out1 = out_buf.getvalue()
    assert "Markdown" in out1
    assert "First 🚀" in out1

    out_buf.truncate(0)
    out_buf.seek(0)
    assert app.handle_input("/render off") is True
    assert app.auto_render is False
    assert "MD " in app._bottom_toolbar("", width=180).value or "| MD |" in app._bottom_toolbar("", width=180).value

    out_buf.truncate(0)
    out_buf.seek(0)
    assert app.run_once("p2") == 0
    out2 = out_buf.getvalue()
    assert "**Second** 🚀" in out2
    assert "Markdown" not in out2

    assert app.handle_input("/render on") is True
    assert app.auto_render is True


def test_sampling_commands_temp_topp_seed_and_cli_flags(tmp_path: Path) -> None:
    from aios_cli.__main__ import build_parser

    parser = build_parser()
    parsed = parser.parse_args(["--mock", "--temp", "0.7", "--topp", "0.9", "--seed", "random"])
    assert parsed.temp == 0.7
    assert parsed.topp == 0.9
    assert parsed.seed == "random"

    transport = MockTransport(vmid=252)
    out_buf = StringIO()
    app = AiosReplApp(
        transport=transport,
        no_color=True,
        history_path=tmp_path / "hist",
        tools_enabled=False,
        init_temp=0.7,
        init_topp=0.9,
        init_seed="1234",
    )
    app.console = Console(file=out_buf, force_terminal=False, no_color=True, width=140)
    assert app.run_once("hello") == 0
    assert transport.sent_lines[:3] == ["/temp 0.7", "/topp 0.9", "/seed 1234"]
    assert app.temp == 0.7
    assert app.topp == 0.9
    assert app.seed == "1234"
    assert "DIRECT·T:0.7" in app._bottom_toolbar("", width=180).value

    assert app.handle_input("/seed random") is True
    assert app.seed == "987654321"
    assert app.handle_input("/temp 0") is True
    assert app.temp == 0.0
    assert "DIRECT·T:" not in app._bottom_toolbar("", width=180).value
    assert app.handle_input("/status") is True
    assert "temp=0.00 · topp=0.90 · seed=987654321" in out_buf.getvalue()


def test_font_setup_dynamic_repo_root_and_wt_profile(tmp_path: Path) -> None:
    import json
    from aios_cli.font_setup import WT_PROFILE_GUID, _update_windows_terminal_profile

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"profiles": {"list": []}}), encoding="utf-8")
    repo_root = tmp_path / "my clone"
    repo_root.mkdir()

    res1 = _update_windows_terminal_profile(
        "Obel Mono",
        settings_path=settings_path,
        repo_root=repo_root,
    )
    assert res1["wt_profile_status"] == "added"
    assert res1["wt_backup_created"] is True
    assert (tmp_path / "settings.json.aios.bak").exists()

    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    prof = next(p for p in saved["profiles"]["list"] if p["guid"] == WT_PROFILE_GUID)
    assert prof["startingDirectory"] == str(repo_root.resolve())
    assert str((repo_root / "aios.ps1").resolve()) in prof["commandline"]
    assert prof["font"]["face"] == "Obel Mono"

    res2 = _update_windows_terminal_profile(
        "Obel Mono",
        settings_path=settings_path,
        repo_root=repo_root,
    )
    assert res2["wt_profile_status"] == "updated"
    assert res2["wt_backup_created"] is False


def test_aios_wt_cmd_and_ps1_vmid_routing() -> None:
    import os
    import shutil
    import subprocess
    import sys

    if sys.platform != "win32":
        pytest.skip("Windows launcher test")

    repo_root = Path(__file__).resolve().parents[2]
    cmd_launcher = repo_root / "aios-wt.cmd"
    ps1_launcher = repo_root / "aios-wt.ps1"
    aios_ps1 = str((repo_root / "aios.ps1").resolve())
    assert cmd_launcher.exists()
    assert ps1_launcher.exists()

    env = os.environ.copy()
    env["AIOS_WT_DRY_RUN"] = "1"

    def run_cmd(cli_args: list[str]) -> dict:
        res = subprocess.run(
            ["cmd.exe", "/c", str(cmd_launcher), *cli_args],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(res.stdout.strip().splitlines()[-1])

    default_payload = run_cmd([])
    assert default_payload["args"] == ["--vmid", "252"]
    assert default_payload["launcher"] == aios_ps1
    assert default_payload["wt_args"][:2] == ["-p", "AIOS CLI"]
    assert "-ExecutionPolicy" in default_payload["wt_args"]
    assert "Bypass" in default_payload["wt_args"]
    assert default_payload["wt_args"][-4:] == ["-File", aios_ps1, "--vmid", "252"]

    for flag in ("--250", "-250", "/250"):
        payload = run_cmd([flag])
        assert payload["args"] == ["--vmid", "250"]

    quoted_payload = run_cmd(["--250", "--once", "hello world"])
    assert quoted_payload["args"] == ["--vmid", "250", "--once", "hello world"]

    explicit_payload = run_cmd(["--vmid", "250"])
    assert explicit_payload["args"] == ["--vmid", "250"]

    ps51 = shutil.which("powershell.exe")
    if ps51:
        for cli_args, expected in (
            ([], ["--vmid", "252"]),
            (["--250"], ["--vmid", "250"]),
        ):
            res = subprocess.run(
                [ps51, "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1_launcher), *cli_args],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(res.stdout.strip().splitlines()[-1])
            assert payload["args"] == expected

