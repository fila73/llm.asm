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
    assert "Qwen3-30B-A3B-Instruct-2507" in buf252.getvalue()
    assert "ctx 0/40960" in app252._bottom_toolbar("").value

    t250 = MockTransport(vmid=250)
    buf250 = StringIO()
    app250 = AiosReplApp(transport=t250, no_color=True, history_path=tmp_path / "h250")
    app250.console = Console(file=buf250, no_color=True, width=120)
    app250._print_banner()
    assert app250.ctx_max == 2048
    assert "Qwen3-0.6B" in buf250.getvalue()
    assert "ctx 0/2048" in app250._bottom_toolbar("").value

    for vmid, expected_model in (
        (253, "Qwen3-Coder-30B-A3B-Instruct"),
        (254, "Qwen3-Next-80B-A3B-Instruct"),
        (255, "Qwen3-235B-A22B-Instruct-2507"),
    ):
        tx = MockTransport(vmid=vmid)
        bx = StringIO()
        ax = AiosReplApp(transport=tx, no_color=True, history_path=tmp_path / f"h{vmid}")
        ax.console = Console(file=bx, no_color=True, width=120)
        ax._print_banner()
        assert ax.ctx_max == 40960
        assert expected_model in bx.getvalue()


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
    assert "idle_deadline = max(time.monotonic(), prefill_until) + idle_timeout" in script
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

    for flag in ("--252", "-252", "/252", "--chat"):
        payload = run_cmd([flag])
        assert payload["args"] == ["--vmid", "252"]

    for flag in ("--253", "-253", "/253", "--coder"):
        payload = run_cmd([flag])
        assert payload["args"] == ["--vmid", "253"]

    for flag in ("--254", "-254", "/254", "--next"):
        payload = run_cmd([flag])
        assert payload["args"] == ["--vmid", "254"]

    for flag in ("--255", "-255", "/255", "--superman"):
        payload = run_cmd([flag])
        assert payload["args"] == ["--vmid", "255"]

    quoted_payload = run_cmd(["--250", "--once", "hello world"])
    assert quoted_payload["args"] == ["--vmid", "250", "--once", "hello world"]

    explicit_payload = run_cmd(["--vmid", "250"])
    assert explicit_payload["args"] == ["--vmid", "250"]

    ps51 = shutil.which("powershell.exe")
    if ps51:
        for cli_args, expected in (
            ([], ["--vmid", "252"]),
            (["--250"], ["--vmid", "250"]),
            (["--coder"], ["--vmid", "253"]),
            (["--next"], ["--vmid", "254"]),
            (["--superman"], ["--vmid", "255"]),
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


def test_vm_registry_and_resolve_vm_target() -> None:
    from aios_cli.vm_registry import (
        DEFAULT_SYSTEM_PROMPT,
        VM_REGISTRY,
        list_vm_profiles,
        resolve_vm_target,
    )

    assert len(DEFAULT_SYSTEM_PROMPT.encode("utf-8")) < 300
    assert set(VM_REGISTRY.keys()) == {250, 252, 253, 254, 255}
    assert [p.vmid for p in list_vm_profiles()] == [250, 252, 253, 254, 255]

    assert resolve_vm_target(253).name == "asm-llm-30b-coder"
    assert resolve_vm_target("CODER").vmid == 253
    assert resolve_vm_target("@next").vmid == 254
    assert resolve_vm_target("superman").vmid == 255
    assert resolve_vm_target("235b").vmid == 255
    assert resolve_vm_target("chat").vmid == 252
    assert resolve_vm_target("small").vmid == 250

    with pytest.raises(ValueError):
        resolve_vm_target("unknown-vm")
    with pytest.raises(ValueError):
        resolve_vm_target("")


def test_system_prompt_flags_repl_clear_and_vm_switch(tmp_path: Path) -> None:
    from aios_cli.__main__ import build_parser, main
    from aios_cli.vm_registry import SYSTEM_PROMPT_AUTO, get_default_system_prompt

    parser = build_parser()
    args_default = parser.parse_args(["--mock"])
    assert args_default.system is None
    assert args_default.no_system is False
    assert args_default.no_coop is False
    assert args_default.mode is None

    args_custom = parser.parse_args(["--mock", "--system", "Be brief.", "--no-coop", "--mode", "trio"])
    assert args_custom.system == "Be brief."
    assert args_custom.no_coop is True
    assert args_custom.mode == "trio"

    assert main(["--mock", "--vmid", "252", "--once", "ahoj"]) == 0
    assert main(["--mock", "--vmid", "252", "--system", "Be brief.", "--once", "ahoj"]) == 0
    assert main(["--mock", "--vmid", "252", "--no-system", "--once", "ahoj"]) == 0

    transport = MockTransport(vmid=252)
    out_buf = StringIO()
    app = AiosReplApp(
        transport=transport,
        no_color=True,
        history_path=tmp_path / "hist",
        tools_enabled=False,
        system_prompt=SYSTEM_PROMPT_AUTO,
    )
    app.console = Console(file=out_buf, force_terminal=False, no_color=True, width=120)

    prompt_252 = get_default_system_prompt(252)
    prompt_253 = get_default_system_prompt(253)
    assert app.run_once("ahoj") == 0
    assert transport.sent_lines[0] == f"/system {prompt_252}"
    assert transport.sent_lines[1] == "ahoj"

    # /clear re-syncs active role-based system prompt
    assert app.handle_input("/clear") is True
    assert transport.sent_lines[-2] == "/clear"
    assert transport.sent_lines[-1] == f"/system {prompt_252}"

    # /system custom, /system off, /system default, and /vm switch auto-sync
    assert app.handle_input("/system Odpovídej česky.") is True
    assert transport.sent_lines[-1] == "/system Odpovídej česky."
    assert app.handle_input("/system") is True
    assert "Odpovídej česky." in out_buf.getvalue()

    assert app.handle_input("/vm coder") is True
    assert app.transport.vmid == 253
    assert app.transport.sent_lines[-1] == "/system Odpovídej česky."

    assert app.handle_input("/system off") is True
    assert app.transport.sent_lines[-1] == "/system off"
    assert app.handle_input("/system default") is True
    assert app.transport.sent_lines[-1] == f"/system {prompt_253}"
    assert app.handle_input("/system") is True
    assert "role-based defaults" in out_buf.getvalue()

    assert app.handle_input("/vm chat") is True
    assert app.transport.vmid == 252
    assert app.transport.sent_lines[-1] == f"/system {prompt_252}"


def test_vm_switching_peer_queries_delegate_and_review(tmp_path: Path) -> None:
    from aios_cli.transport import MockProxmoxController

    proxmox = MockProxmoxController()
    transport = MockTransport(vmid=252, proxmox=proxmox)
    coder_peer = transport.clone_for_vm(253)
    coder_peer.canned_responses = [
        "```python\ndef qs(a):\n    return a\n```",
        "Delegated answer",
        "Injected answer",
    ]
    next_peer = transport.clone_for_vm(254)
    next_peer.canned_responses = ["Looks good, watch recursion depth."]

    out_buf = StringIO()
    app = AiosReplApp(
        transport=transport,
        no_color=True,
        history_path=tmp_path / "hist",
        tools_enabled=False,
        proxmox=proxmox,
    )
    app.console = Console(file=out_buf, force_terminal=False, no_color=True, width=140)

    assert app.handle_input("/vm list") is True
    listed = out_buf.getvalue()
    assert "253" in listed
    assert "Qwen3-Coder-30B-A3B-Instruct" in listed

    # One-shot @coder does not permanently switch active VM (stays 252)
    assert app.handle_input("@coder Napiš quicksort") is True
    assert app.transport.vmid == 252
    assert "[VM 253 · Qwen3-Coder-30B-A3B-Instruct]" in out_buf.getvalue()
    assert coder_peer.sent_lines[-1] == "Napiš quicksort"

    # /review defaults to next (254) and sends extracted code block
    assert app.handle_input("/review") is True
    assert "[VM 254 · Qwen3-Next-80B-A3B-Instruct]" in out_buf.getvalue()
    assert "def qs(a):" in next_peer.sent_lines[-1]

    # /delegate and /delegate!
    assert app.handle_input("/delegate coder Write helper") is True
    assert coder_peer.sent_lines[-1] == "Write helper"
    sent_252_before = len(transport.sent_lines)
    assert app.handle_input("/delegate! coder Return JSON") is True
    assert len(transport.sent_lines) == sent_252_before + 1
    assert "<tool_response>[ask_vm ok]" in transport.sent_lines[-1]
    assert "Injected answer" in transport.sent_lines[-1]

    # /vm switches active VM; invalid target stays safe
    assert app.handle_input("/vm nonexistent") is True
    assert "Neznámá VM" in out_buf.getvalue()
    assert app.handle_input("/vm next") is True
    assert app.transport.vmid == 254
    assert app.ctx_max == 40960


def test_proxmox_parsers_and_mode_switching(tmp_path: Path) -> None:
    from aios_cli.transport import MockProxmoxController, parse_free_mem_gb, parse_qm_list

    qm_sample = (
        "      VMID NAME                 STATUS     MEM(MB)    BOOTDISK(GB) PID\n"
        "       250 asm-llm-os           stopped    2048               0.00 0\n"
        "       252 asm-llm-30b-instruct running    8192               0.00 1001\n"
        "       253 asm-llm-30b-coder    running    8192               0.00 1002\n"
        "       254 asm-llm-next-80b     stopped    8192               0.00 0\n"
    )
    parsed_vms = parse_qm_list(qm_sample)
    assert parsed_vms[252]["status"] == "running"
    assert parsed_vms[250]["mem_mb"] == 2048
    assert 255 not in parsed_vms

    free_sample = (
        "               total        used        free      shared  buff/cache   available\n"
        "Mem:          257680       12345      240000          12        5335      243500\n"
        "Swap:           8191           0        8191\n"
    )
    assert parse_free_mem_gb(free_sample) == round(243500 / 1024.0, 2)

    # Missing 255 gives deploy instructions
    proxmox_no_255 = MockProxmoxController(vms=parsed_vms, free_mem_gb=190.5)
    buf1 = StringIO()
    app1 = AiosReplApp(
        transport=MockTransport(vmid=252, proxmox=proxmox_no_255),
        no_color=True,
        history_path=tmp_path / "h1",
        proxmox=proxmox_no_255,
    )
    app1.console = Console(file=buf1, force_terminal=False, no_color=True, width=140)
    assert app1.handle_input("/mode status") is True
    assert "190.5 GiB" in buf1.getvalue()
    assert app1.switch_mode("superman") is False
    assert "scripts/deploy_superman_235b.sh" in buf1.getvalue()

    # Present 255 switches cleanly between superman and trio
    proxmox_full = MockProxmoxController(free_mem_gb=200.0)
    proxmox_full.vms[253]["status"] = "running"
    buf2 = StringIO()
    app2 = AiosReplApp(
        transport=MockTransport(vmid=252, proxmox=proxmox_full),
        no_color=True,
        history_path=tmp_path / "h2",
        proxmox=proxmox_full,
    )
    app2.console = Console(file=buf2, force_terminal=False, no_color=True, width=140)

    assert app2.handle_input("/mode superman") is True
    assert app2.transport.vmid == 255
    assert proxmox_full.vms[252]["status"] == "stopped"
    assert proxmox_full.vms[253]["status"] == "stopped"
    assert proxmox_full.vms[255]["status"] == "running"

    assert app2.handle_input("/mode trio") is True
    assert app2.transport.vmid == 252
    assert proxmox_full.vms[255]["status"] == "stopped"
    assert proxmox_full.vms[252]["status"] == "running"
    assert proxmox_full.vms[253]["status"] == "running"
    assert proxmox_full.vms[254]["status"] == "running"


def test_deploy_superman_script_present_and_lf() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "deploy_superman_235b.sh"
    assert script_path.is_file()
    raw = script_path.read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    assert "Qwen/Qwen3-235B-A22B-Instruct-2507" in text
    assert "jedna/jedna" in text
    assert "/mnt/aios-superman" in text
    assert "--workers" in text
    assert "2097152" in text
    assert "40960" in text
    assert "255" in text
    assert "0x400000000" not in text  # fixed 16 GiB addr lies inside guest RAM for 16384 MiB; computed instead
    assert "asm-llm-30b-os.iso" in text
    # Wave 2.3: verified exporter flags, scsi cdrom, 12 GiB RAM (6144 MiB per NUMA node), CT 251 fallback.
    assert "--out " in text and "--output" not in text
    assert 'mkdir -p "${MOUNT_DIR}/.tmp"' in text and '--tmp-dir "${MOUNT_DIR}/.tmp"' in text
    assert "ide2" not in text
    assert "--scsihw virtio-scsi-pci" in text
    assert '--scsi0 "${ISO_STORAGE},media=cdrom"' in text
    assert "--boot order=scsi0" in text and "--balloon 0" in text
    assert 'VM_MEMORY_MB="${VM_MEMORY_MB:-16384}"' in text and "--memory 8192" not in text
    assert '--memory "${VM_MEMORY_MB}"' in text and 'VM_NODE_MB="${VM_NODE_MB:-$((VM_MEMORY_MB / 2))}"' in text
    assert text.count("memory=${VM_NODE_MB}") == 2 and "memory=4096" not in text
    assert 'VM_MAXMEM="${VM_MAXMEM:-160G}"' in text
    assert "-m ${VM_MEMORY_MB},slots=${VM_NVDIMM_SLOTS},maxmem=${VM_MAXMEM}" in text
    assert 'LV_SIZE="${LV_SIZE:-160G}"' in text and "mkfs.ext4 -F -m 1" in text
    assert "defaults,noatime,nofail" in text
    assert '${MODEL_BIN}.done' in text and 'FORCE_EXPORT' in text and 'FORCE_RECONFIGURE' in text
    assert "getent hosts deb.debian.org" in text and "qm config" in text
    assert text.count("qm set") == 1 and text.count("qm create") == 1
    assert 'EXPORT_CT="${EXPORT_CT:-251}"' in text
    assert "trap cleanup_ct EXIT" in text and "pct destroy" in text and "--purge" in text
    assert "import numpy, requests" in text
    # Safety hardening: phases, preflight, protected IDs, computed NVDIMM address, done marker after checks.
    for phase in ("preflight)", "provision)", "export)", "vm)", "cleanup)", "all)"):
        assert phase in text
    assert 'PHASE="${1:-${PHASE:-all}}"' in text
    assert 'PROTECTED_IDS="${PROTECTED_IDS:-105 106 250 252 253 254}"' in text
    assert "check_pool_space" in text and "POOL_MIN_FREE_GIB" in text and "metadata_percent" in text
    assert "check_ct_storage" in text and "check_mount_not_root" in text
    assert 'export TMPDIR="${MOUNT_DIR}/.tmp"' in text
    assert "check_host_memory" in text and "MemAvailable" in text and "TRIO_IDS" in text
    assert 'NVDIMM_ADDR="${NVDIMM_ADDR:-' in text and "addr=${NVDIMM_ADDR}" in text and "unarmed=on" in text
    assert "512 * GIB" in text
    assert 'pct push "${EXPORT_CT}" "${EXPORT_SCRIPT}"' in text and "fstrim" in text
    assert text.index(': > "${MODEL_DONE}"') > text.index("MIN_MODEL_GIB * GIB ))")
    # Only VM 255 / CT 251 are written to: no qm start/stop/destroy etc. anywhere.
    assert not re.search(r"\bqm (start|stop|shutdown|reset|destroy|resume|suspend)\b", text)
    assert not re.search(r"\bpct (set|resize)\b", text)


def test_proxmox_controller_start_vm_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    from aios_cli.transport import ProxmoxController

    calls: list[tuple[list[str], float | None]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs.get("timeout")))  # type: ignore[arg-type]
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    ctrl = ProxmoxController(host="10.0.1.63", user="root")
    ctrl.start_vm(253)

    assert len(calls) == 1
    cmd, timeout = calls[0]
    assert cmd[-5:] == ["qm", "start", "253", "--timeout", "300"]
    assert timeout == 310.0



# ---------------------------------------------------------------------------
# Wave 2.2: 16 KiB serial line budget and chunked relay
# ---------------------------------------------------------------------------


def test_serial_max_bytes_is_16kib_and_prepare_serial_line_boundaries() -> None:
    from aios_cli.transport import SERIAL_MAX_BYTES, prepare_serial_line

    assert SERIAL_MAX_BYTES == 16383
    exact = "a" * SERIAL_MAX_BYTES
    line, _, truncated = prepare_serial_line(exact)
    assert line == exact and truncated is False

    line, _, truncated = prepare_serial_line(exact + "b")
    assert truncated is True and len(line.encode("utf-8")) == SERIAL_MAX_BYTES

    # 2-byte char straddling the limit: 16382 ASCII + "é" (2 B) -> cut before the char.
    line, _, truncated = prepare_serial_line("a" * (SERIAL_MAX_BYTES - 1) + "é")
    assert truncated is True
    assert line == "a" * (SERIAL_MAX_BYTES - 1)

    # 4-byte emoji straddling the limit.
    line, _, truncated = prepare_serial_line("a" * (SERIAL_MAX_BYTES - 2) + "🚀")
    assert truncated is True
    assert line == "a" * (SERIAL_MAX_BYTES - 2)
    line.encode("utf-8").decode("utf-8")


def test_relay_script_sends_in_paced_chunks_and_keeps_deadline_invariants() -> None:
    from aios_cli.transport import (
        SERIAL_ECHO_WINDOW,
        SERIAL_SEND_CHUNK,
        _build_remote_relay_script,
    )

    assert SERIAL_SEND_CHUNK == 64
    script = _build_remote_relay_script(252, "aGVsbG8=", timeout=120.0, max_total_timeout=1800.0)
    compile(script, "<relay>", "exec")
    assert "CHUNK = 64" in script
    assert f"ECHO_WINDOW = {SERIAL_ECHO_WINDOW}" in script
    assert "sock.sendall(data[sent:sent + CHUNK])" in script
    assert "select.select([sock]" in script
    assert "echo stalled" in script
    assert "sock.sendall(payload" not in script
    assert "idle_deadline = max(time.monotonic(), prefill_until) + idle_timeout" in script
    assert "total_deadline = now + max_total_timeout" in script
    # Idle/total deadlines start only after the chunked send finished.
    assert script.index("while sent < len(data)") < script.index("total_deadline = now")


def test_relay_script_roundtrip_16kib_with_echo_server() -> None:
    import base64
    import socket
    import subprocess
    import sys
    import threading

    from aios_cli.transport import SERIAL_MAX_BYTES, _build_remote_relay_script, clean_serial_output

    payload = ("Příliš žluťoučký kůň " * 2000).encode("utf-8")[:SERIAL_MAX_BYTES].decode("utf-8", "ignore")
    # Python on Windows has no AF_UNIX: run the generated script against a loopback TCP echo server.
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    received = bytearray()

    def serve() -> None:
        conn, _ = srv.accept()
        while not received.endswith(b"\r\n"):
            data = conn.recv(64)
            if not data:
                return
            received.extend(data)
            conn.sendall(data)  # guest echoes every byte
        conn.sendall(b"\nok answer\n[asm-llm-os] boot: x\nasm-llm> ")
        conn.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    script = _build_remote_relay_script(
        252, base64.b64encode(payload.encode("utf-8")).decode("ascii"), timeout=10.0, max_total_timeout=30.0
    )
    script = script.replace("socket.AF_UNIX", "socket.AF_INET").replace(
        "sock.connect(sock_path)", f"sock.connect(('127.0.0.1', {port}))"
    )
    assert f"{port}" in script
    res = subprocess.run([sys.executable, "-u", "-"], input=script.encode("utf-8"), capture_output=True, timeout=60)
    t.join(timeout=5)
    srv.close()
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    assert bytes(received) == payload.encode("utf-8") + b"\r\n"
    answer, _ = clean_serial_output(res.stdout.decode("utf-8"), payload)
    assert answer == "ok answer"


def test_relay_script_peer_close_while_draining_echo_after_full_send_is_not_an_error() -> None:
    """Echo, prompt and EOF may all arrive before the send loop's last drain (seen as a flaky 16 KiB test)."""
    import base64
    import socket
    import subprocess
    import sys
    import threading

    from aios_cli.transport import _build_remote_relay_script

    payload = "hello"
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    def serve() -> None:
        conn, _ = srv.accept()
        received = bytearray()
        while not received.endswith(b"\r\n"):
            data = conn.recv(64)
            if not data:
                return
            received.extend(data)
            conn.sendall(data)
        conn.sendall(b"\nok answer\nasm-llm> ")
        conn.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    script = _build_remote_relay_script(
        252, base64.b64encode(payload.encode("utf-8")).decode("ascii"), timeout=10.0, max_total_timeout=30.0
    )
    send_line = "sock.sendall(data[sent:sent + CHUNK])"
    assert send_line in script
    # Delay the drain so the peer has echoed, answered and closed before the first select().
    script = (
        script.replace("socket.AF_UNIX", "socket.AF_INET")
        .replace("sock.connect(sock_path)", f"sock.connect(('127.0.0.1', {port}))")
        .replace(send_line, send_line + "; time.sleep(0.5)")
    )
    res = subprocess.run([sys.executable, "-u", "-"], input=script.encode("utf-8"), capture_output=True, timeout=60)
    t.join(timeout=5)
    srv.close()
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    assert res.stdout.endswith(b"ok answer\nasm-llm> ")


def test_relay_script_prompt_seen_during_echo_drain_does_not_wait_for_idle_timeout() -> None:
    """The prompt may arrive while the send loop drains echo; the socket stays open afterwards."""
    import base64
    import socket
    import subprocess
    import sys
    import threading
    import time

    from aios_cli.transport import _build_remote_relay_script

    payload = "hello"
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    done = threading.Event()

    def serve() -> None:
        conn, _ = srv.accept()
        received = bytearray()
        while not received.endswith(b"\r\n"):
            data = conn.recv(64)
            if not data:
                return
            received.extend(data)
            if received.endswith(b"\r\n"):
                conn.sendall(data + b"ok\nasm-llm> ")  # echo + answer + prompt in one burst
            else:
                conn.sendall(data)
        done.wait(timeout=30)  # keep the socket OPEN: only the prompt can end the relay
        conn.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    script = _build_remote_relay_script(
        252, base64.b64encode(payload.encode("utf-8")).decode("ascii"), timeout=8.0, max_total_timeout=60.0
    )
    script = script.replace("socket.AF_UNIX", "socket.AF_INET").replace(
        "sock.connect(sock_path)", f"sock.connect(('127.0.0.1', {port}))"
    )
    # Make the race deterministic: after sending, give the server time to answer so the
    # prompt is already readable when the send loop drains echo.
    script = script.replace(
        "sent += min(CHUNK, len(data) - sent)", "sent += min(CHUNK, len(data) - sent); time.sleep(0.5)", 1
    )
    assert "time.sleep(0.5)" in script
    t0 = time.monotonic()
    try:
        res = subprocess.run([sys.executable, "-u", "-"], input=script.encode("utf-8"), capture_output=True, timeout=60)
    finally:
        done.set()
        srv.close()
    elapsed = time.monotonic() - t0
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    assert elapsed < 6, f"relay waited {elapsed:.1f}s (idle timeout) instead of seeing the prompt"
    assert b"asm-llm> " in res.stdout
