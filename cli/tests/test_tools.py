"""Unit tests for local tool calling in `aios_cli`."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

from rich.console import Console

from aios_cli.__main__ import build_parser
from aios_cli.app import AiosReplApp
from aios_cli.tools import (
    ToolCall,
    ToolExecutor,
    ToolResult,
    build_tool_primer,
    format_tool_result_for_model,
    parse_tool_calls,
)
from aios_cli.transport import MockTransport


def test_build_tool_primer_fits_serial_budget() -> None:
    primer = build_tool_primer()
    assert "\n" not in primer
    assert len(primer.encode("utf-8")) <= 315
    assert "<tool_call>" in primer
    assert "search_text(path,pattern)" in primer
    assert "ask_vm(target,prompt)" in primer
    assert '"TOOL"' not in primer

    no_coop_primer = build_tool_primer(include_coop=False)
    assert "ask_vm" not in no_coop_primer
    assert len(no_coop_primer.encode("utf-8")) <= 315


def test_parse_tool_calls_standard_and_qwen_malformed() -> None:
    std = '<tool_call>{"name":"read_file","arguments":{"path":"notes.txt"}}</tool_call>'
    calls = parse_tool_calls(std)
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "notes.txt"}

    # Qwen3-0.6B often closes with `>` instead of `</tool_call>` or stops at EOF.
    malformed_gt = '<tool_call>\n```json\n{"name":"list_dir","arguments":{"path":"sub"}}\n```>'
    calls_gt = parse_tool_calls(malformed_gt)
    assert len(calls_gt) == 1
    assert calls_gt[0].name == "list_dir"
    assert calls_gt[0].arguments == {"path": "sub"}

    malformed_eof = '<tool_call>{"name":"powershell","arguments":{"cmd":"Get-Date"}}'
    calls_eof = parse_tool_calls(malformed_eof)
    assert len(calls_eof) == 1
    assert calls_eof[0].name == "powershell"
    assert calls_eof[0].arguments == {"command": "Get-Date"}


def test_parse_tool_calls_fallbacks_aliases_and_filtering() -> None:
    fenced = 'Sure:\n```json\n{"name":"write_file","arguments":{"file_path":"a.txt","text":"hi"}}\n```'
    calls_fenced = parse_tool_calls(fenced)
    assert len(calls_fenced) == 1
    assert calls_fenced[0].name == "write_file"
    assert calls_fenced[0].arguments == {"path": "a.txt", "content": "hi"}

    bare = 'Result: {"name": "read_file", "params": {"filepath": "b.txt"}} done.'
    calls_bare = parse_tool_calls(bare)
    assert len(calls_bare) == 1
    assert calls_bare[0].arguments == {"path": "b.txt"}

    alias_more = '<tool_call>{"name":"write_file","arguments":{"file":"c.txt","data":"yo"}}</tool_call>'
    calls_more = parse_tool_calls(alias_more)
    assert calls_more[0].arguments == {"path": "c.txt", "content": "yo"}

    unknown = '<tool_call>{"name":"rm_rf","arguments":{"path":"/"}}</tool_call>'
    assert parse_tool_calls(unknown) == []
    assert len(parse_tool_calls(unknown, allowed_names={"rm_rf"})) == 1


def test_parse_tool_calls_flat_and_stringified_args() -> None:
    flat_tag = '<tool_call>{"name":"write_file","path":"pokus.txt","content":"Haiku o tom, jak umírá podzim."}</tool_call>'
    calls = parse_tool_calls(flat_tag)
    assert len(calls) == 1
    assert calls[0].name == "write_file"
    assert calls[0].arguments == {
        "path": "pokus.txt",
        "content": "Haiku o tom, jak umírá podzim.",
    }

    flat_bare = 'Calling {"name":"write_file","path":"a.txt","content":"hi"} now.'
    calls_bare = parse_tool_calls(flat_bare)
    assert len(calls_bare) == 1
    assert calls_bare[0].arguments == {"path": "a.txt", "content": "hi"}

    # Bare JSON without any arguments should still be ignored to avoid false positives.
    assert parse_tool_calls('Example: {"name":"list_dir"}') == []

    stringified = '<tool_call>{"name":"read_file","arguments":"{\\"path\\":\\"README.md\\"}"}</tool_call>'
    calls_str = parse_tool_calls(stringified)
    assert len(calls_str) == 1
    assert calls_str[0].arguments == {"path": "README.md"}


def test_tool_executor_files_and_dirs(tmp_path: Path) -> None:
    executor = ToolExecutor(cwd=tmp_path, max_result_bytes=120)

    empty_list = executor.execute(ToolCall(name="list_dir", arguments={"path": ""}))
    assert empty_list.ok is True
    assert empty_list.output == "(empty directory)"

    write_res = executor.execute(
        ToolCall(
            name="write_file",
            arguments={"path": "nested/hello.txt", "content": "line1\nline2\nline3\n"},
        )
    )
    assert write_res.ok is True
    assert "Wrote 18 bytes" in write_res.output

    append_res = executor.execute(
        ToolCall(
            name="write_file",
            arguments={"path": "nested/hello.txt", "content": "line4\n", "append": True},
        )
    )
    assert append_res.ok is True

    read_full = executor.execute(ToolCall(name="read_file", arguments={"path": "nested/hello.txt"}))
    assert read_full.ok is True
    assert read_full.output == "[file=hello.txt lines=4 bytes=24]\nline1\nline2\nline3\nline4\n"

    read_slice = executor.execute(
        ToolCall(
            name="read_file",
            arguments={"path": "nested/hello.txt", "start_line": 2, "end_line": 3},
        )
    )
    assert read_slice.ok is True
    assert read_slice.output == "[file=hello.txt lines=4 bytes=24]\n2: line2\n3: line3"

    missing = executor.execute(ToolCall(name="read_file", arguments={"path": "missing.txt"}))
    assert missing.ok is False

    # UTF-8 truncation boundary check
    utf8_payload = "Příliš žluťoučký kůň 🚀 " * 20
    executor.execute(
        ToolCall(name="write_file", arguments={"path": "utf8.txt", "content": utf8_payload})
    )
    read_trunc = executor.execute(ToolCall(name="read_file", arguments={"path": "utf8.txt"}))
    assert read_trunc.ok is True
    assert read_trunc.truncated is True
    encoded = read_trunc.output.encode("utf-8")
    assert len(encoded) <= 120
    assert encoded.decode("utf-8") == read_trunc.output

    listed = executor.execute(ToolCall(name="list_dir", arguments={}))
    assert listed.ok is True
    assert "nested/" in listed.output
    assert "utf8.txt (" in listed.output


def test_tool_executor_powershell(tmp_path: Path) -> None:
    executor = ToolExecutor(cwd=tmp_path)

    ok_res = executor.execute(
        ToolCall(name="powershell", arguments={"command": "Write-Output 'hello-aios'"})
    )
    assert ok_res.ok is True
    assert "exit_code=0" in ok_res.output
    assert "hello-aios" in ok_res.output

    err_res = executor.execute(
        ToolCall(
            name="powershell",
            arguments={"command": "[Console]::Error.WriteLine('boom-err'); exit 3"},
        )
    )
    assert err_res.ok is False
    assert "exit_code=3" in err_res.output
    assert "boom-err" in err_res.output

    timeout_res = executor.execute(
        ToolCall(name="powershell", arguments={"command": "Start-Sleep -Seconds 3", "timeout": 1})
    )
    assert timeout_res.ok is False
    assert "timed out" in timeout_res.output.lower()


def test_format_tool_result_for_model_utf8_single_line() -> None:
    raw = "řádek 1\r\nřádek 2\n\x07\x00" + ("🚀" * 300)
    res = ToolResult(name="read_file", ok=True, output=raw)
    formatted = format_tool_result_for_model(res, max_bytes=200)
    assert "\n" not in formatted
    assert "\r" not in formatted
    assert "\x07" not in formatted
    assert formatted.startswith("<tool_response>[read_file ok] řádek 1 | řádek 2 | ")
    assert formatted.endswith("</tool_response>")
    encoded = formatted.encode("utf-8")
    assert len(encoded) <= 200
    assert encoded.decode("utf-8") == formatted


def _make_test_app(tmp_path: Path, **kwargs) -> tuple[AiosReplApp, MockTransport, StringIO]:
    kwargs.setdefault("workflow_mode", "off")
    transport = MockTransport()
    buf = StringIO()
    app = AiosReplApp(
        transport=transport,
        no_color=True,
        history_path=tmp_path / "hist",
        cwd=tmp_path,
        **kwargs,
    )
    app.console = Console(file=buf, no_color=True, width=120)
    return app, transport, buf


def test_app_readonly_tool_loop_auto_executes(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("alpha-beta-gamma", encoding="utf-8")
    app, transport, _ = _make_test_app(tmp_path)
    transport.canned_responses = [
        '<tool_call>{"name":"read_file","arguments":{"path":"secret.txt"}}</tool_call>',
        "The file contains alpha-beta-gamma.",
    ]

    confirm_called = False

    def _confirm(_call: ToolCall) -> str:
        nonlocal confirm_called
        confirm_called = True
        return "n"

    result = app.send_and_render("What is in secret.txt?", confirm_tool_fn=_confirm)
    assert result is not None
    assert confirm_called is False
    assert result.answer == "The file contains alpha-beta-gamma."
    assert len(transport.sent_lines) == 2
    assert transport.sent_lines[0].startswith(build_tool_primer() + " User: ")
    assert (
        transport.sent_lines[1]
        == "<tool_response>[read_file ok] [file=secret.txt lines=1 bytes=16] | alpha-beta-gamma</tool_response>"
    )
    assert app.tools_primed is True


def test_app_mutating_tool_confirmation_deny_once_always(tmp_path: Path) -> None:
    # Deny with 'n'
    app, transport, _ = _make_test_app(tmp_path)
    transport.canned_responses = [
        '<tool_call>{"name":"write_file","arguments":{"path":"out.txt","content":"denied"}}</tool_call>',
        "Okay, not written.",
    ]
    app.send_and_render("Write out.txt", confirm_tool_fn=lambda _c: "n")
    assert not (tmp_path / "out.txt").exists()
    assert "<tool_response>[write_file error] Denied by user</tool_response>" == transport.sent_lines[1]
    assert app.auto_approve is False

    # Approve once with 'y'
    transport.canned_responses = [
        '<tool_call>{"name":"write_file","arguments":{"path":"out.txt","content":"accepted"}}</tool_call>',
        "Written.",
    ]
    app.send_and_render("Write out.txt", confirm_tool_fn=lambda _c: "y")
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "accepted"
    assert app.auto_approve is False

    # Approve always with 'a' -> subsequent mutating call does not prompt
    prompts_seen: list[str] = []

    def _confirm_always(call: ToolCall) -> str:
        prompts_seen.append(call.name)
        return "a"

    transport.canned_responses = [
        '<tool_call>{"name":"write_file","arguments":{"path":"one.txt","content":"1"}}</tool_call>',
        '<tool_call>{"name":"powershell","arguments":{"command":"Write-Output \'ok\'"}}</tool_call>',
        "Both done.",
    ]
    res = app.send_and_render("Do both", confirm_tool_fn=_confirm_always)
    assert res is not None
    assert res.answer == "Both done."
    assert prompts_seen == ["write_file"]
    assert app.auto_approve is True
    assert (tmp_path / "one.txt").read_text(encoding="utf-8") == "1"


def test_app_max_tool_steps_stops_infinite_loop(tmp_path: Path) -> None:
    (tmp_path / "loop.txt").write_text("x", encoding="utf-8")
    app, transport, _ = _make_test_app(tmp_path, max_tool_steps=2)
    transport.canned_responses = [
        '<tool_call>{"name":"read_file","arguments":{"path":"loop.txt"}}</tool_call>',
        '<tool_call>{"name":"read_file","arguments":{"path":"loop.txt"}}</tool_call>',
        '<tool_call>{"name":"read_file","arguments":{"path":"loop.txt"}}</tool_call>',
        "Should not reach 4th call",
    ]
    app.send_and_render("Loop please")
    # 1 initial user turn + 2 tool result turns = 3 total serial sends
    assert len(transport.sent_lines) == 3


def test_app_local_tool_commands_and_reset_behavior(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "readme.md").write_text("hello world", encoding="utf-8")

    app, transport, buf = _make_test_app(tmp_path)

    # First normal turn primes tools; /clear resets tools_primed
    app.send_and_render("ahoj")
    assert app.tools_primed is True
    app.send_and_render("/clear")
    assert app.tools_primed is False
    assert transport.sent_lines[-1] == "/clear"

    # Remote command does not get primer
    app.send_and_render("/think")
    assert transport.sent_lines[-1] == "/think"
    assert app.tools_primed is False

    # Context reset message in raw_text resets tools_primed
    app.send_and_render("prime again")
    assert app.tools_primed is True
    transport.canned_responses = ["[chat] context full, resetting KV-cache\nDone"]
    app.send_and_render("overflow")
    assert app.tools_primed is False

    # /tools, /cwd, /read, /ps, /ps!
    assert app.handle_input("/tools list") is True
    assert "read_file" in buf.getvalue()
    assert app.handle_input("/tools auto") is True
    assert app.auto_approve is True
    assert app.handle_input("/tools ask") is True
    assert app.auto_approve is False
    assert app.handle_input("/tools off") is True
    assert app.tools_enabled is False
    assert app.handle_input("/tools on") is True
    assert app.tools_enabled is True

    assert app.handle_input(f"/cwd {sub}") is True
    assert app.tool_executor.cwd == sub.resolve()

    assert app.handle_input("/read readme.md") is True
    assert "hello world" in buf.getvalue()

    assert app.handle_input("/ps Write-Output 'ps-test'") is True
    assert "ps-test" in buf.getvalue()

    sent_before = len(transport.sent_lines)
    assert app.handle_input("/ps! Write-Output 'to-model'") is True
    assert len(transport.sent_lines) == sent_before + 1
    assert "<tool_response>[powershell ok]" in transport.sent_lines[-1]
    assert "to-model" in transport.sent_lines[-1]


def test_cli_parser_tool_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(["--mock", "--no-tools", "--auto-approve", "--cwd", "C:/temp"])
    assert args.mock is True
    assert args.no_tools is True
    assert args.auto_approve is True
    assert args.cwd == "C:/temp"


def test_ask_vm_and_ask_coder_tools_and_coop_toggle(tmp_path: Path) -> None:
    seen_calls: list[tuple[str, str]] = []

    def _peer(target: str, prompt: str) -> str:
        seen_calls.append((target, prompt))
        return f"peer[{target}]: {prompt}"

    executor = ToolExecutor(cwd=tmp_path, peer_query_fn=_peer)
    r1 = executor.execute(ToolCall(name="ask_vm", arguments={"target": "next", "prompt": "check arch"}))
    assert r1.ok is True
    assert r1.output == "peer[next]: check arch"

    r2 = executor.execute(ToolCall(name="ask_coder", arguments={"question": "write fn"}))
    assert r2.ok is True
    assert r2.output == "peer[coder]: write fn"
    assert seen_calls == [("next", "check arch"), ("coder", "write fn")]

    parsed_alias = parse_tool_calls('<tool_call>{"name":"ask_vm","arguments":{"vm":"next","task":"audit"}}</tool_call>')
    assert len(parsed_alias) == 1
    assert parsed_alias[0].arguments == {"target": "next", "prompt": "audit"}

    no_peer_exec = ToolExecutor(cwd=tmp_path)
    r3 = no_peer_exec.execute(ToolCall(name="ask_vm", arguments={"target": "coder", "prompt": "hi"}))
    assert r3.ok is False

    # End-to-end tool loop in AiosReplApp
    app, transport, buf = _make_test_app(tmp_path)
    coder_peer = transport.clone_for_vm(253)
    coder_peer.canned_responses = ["def fib(n): return n"]
    transport.canned_responses = [
        '<tool_call>{"name":"ask_vm","arguments":{"target":"coder","prompt":"fib in python"}}</tool_call>',
        "Coder says: def fib(n): return n",
    ]
    res = app.send_and_render("Ask coder for fib")
    assert res is not None
    assert "def fib(n): return n" in res.answer
    assert coder_peer.sent_lines[-1] == "fib in python"
    assert "<tool_response>[ask_vm ok] def fib(n): return n</tool_response>" == transport.sent_lines[1]

    # /coop off prevents ask_vm tool calls from being parsed/executed
    assert app.handle_input("/coop off") is True
    assert "vypnuta" in buf.getvalue()
    assert app.handle_input("/coop status") is True
    assert "Coop: OFF" in buf.getvalue()
    transport.canned_responses = [
        '<tool_call>{"name":"ask_coder","arguments":{"prompt":"should not run"}}</tool_call>'
    ]
    before_coder = len(coder_peer.sent_lines)
    app.send_and_render("try coop off")
    assert len(coder_peer.sent_lines) == before_coder
