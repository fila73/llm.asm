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

    # Approve always with 'a' -> approves only that tool name for the session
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
    # 'a' is scoped to the tool NAME: powershell still prompts, global auto_approve stays off
    assert prompts_seen == ["write_file", "powershell"]
    assert app.auto_approve is False
    assert app.session_approved == {"write_file", "powershell"}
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


# ---------------------------------------------------------------------------
# Tool-layer hardening: policy lives in ToolExecutor, app.py only asks
# ---------------------------------------------------------------------------

import json
import time

import pytest

from aios_cli import tools as tools_mod


def _call(name: str, **args) -> ToolCall:
    return ToolCall(name=name, arguments=args)


def test_needs_confirmation_policy_matrix(tmp_path: Path) -> None:
    ex = ToolExecutor(cwd=tmp_path)
    outside = tmp_path.parent / "outside.txt"
    assert ex.needs_confirmation(_call("read_file", path="a.txt")) is False
    assert ex.needs_confirmation(_call("read_file", path="scratch/a.txt")) is False
    assert ex.needs_confirmation(_call("read_file", path="../outside.txt")) is True
    assert ex.needs_confirmation(_call("read_file", path=str(outside))) is True
    assert ex.needs_confirmation(_call("list_dir")) is False
    assert ex.needs_confirmation(_call("list_dir", path="..")) is True
    assert ex.needs_confirmation(_call("search_text", path=str(tmp_path.parent), pattern="x")) is True
    assert ex.needs_confirmation(_call("write_file", path="scratch/x.py", content="")) is False
    assert ex.needs_confirmation(_call("write_file", path="x.py", content="")) is True
    assert ex.needs_confirmation(_call("run_pytest")) is True
    assert ex.needs_confirmation(_call("powershell", command="ls")) is True
    assert ex.needs_confirmation(_call("ask_vm", target="coder", prompt="p")) is False
    assert ex.needs_confirmation(_call("ask_coder", prompt="p")) is False


def _tool_call_text(name: str, **args) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"


@pytest.mark.parametrize("kind", ["dotdot", "absolute"])
def test_main_loop_read_outside_workspace_prompts_and_can_be_denied(tmp_path: Path, kind: str) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")
    app, transport, _ = _make_test_app(work)
    target = "../secret.txt" if kind == "dotdot" else str(tmp_path / "secret.txt").replace("\\", "/")
    transport.canned_responses = [_tool_call_text("read_file", path=target), "Nope."]
    seen: list[str] = []

    def _confirm(call: ToolCall) -> str:
        seen.append(call.name)
        return "n"

    app.send_and_render("read it", confirm_tool_fn=_confirm)
    assert seen == ["read_file"]
    assert "TOP_SECRET" not in transport.sent_lines[1]
    assert "Denied by user" in transport.sent_lines[1]


def test_scratch_write_then_pytest_prompts_in_ask_mode_but_not_under_auto_approve(tmp_path: Path) -> None:
    def _script() -> list[str]:
        return [
            _tool_call_text("write_file", path="scratch/t/test_a.py", content="def test_a():\n    assert True\n"),
            _tool_call_text("run_pytest", path="scratch/t/test_a.py"),
            "done",
        ]

    (tmp_path / "ask").mkdir()
    app, transport, _ = _make_test_app(tmp_path / "ask")
    transport.canned_responses = _script()
    seen: list[str] = []

    def _confirm(call: ToolCall) -> str:
        seen.append(call.name)
        return "n"

    app.send_and_render("go", confirm_tool_fn=_confirm)
    assert seen == ["run_pytest"]
    assert "[run_pytest error] Denied by user" in transport.sent_lines[-1]

    (tmp_path / "auto").mkdir()
    app2, transport2, _ = _make_test_app(tmp_path / "auto", auto_approve=True)
    transport2.canned_responses = _script()
    seen2: list[str] = []
    app2.send_and_render("go", confirm_tool_fn=lambda c: seen2.append(c.name) or "n")
    assert seen2 == []
    assert "[run_pytest ok]" in transport2.sent_lines[-1]


def test_always_answer_is_scoped_to_tool_name_and_cleared_by_tools_ask(tmp_path: Path) -> None:
    app, _transport, _ = _make_test_app(tmp_path)
    assert app._confirm_tool_call(_call("run_pytest"), confirm_tool_fn=lambda _c: "a") is True
    assert app.auto_approve is False
    assert app._tool_is_approved("run_pytest") is True
    assert app._tool_is_approved("powershell") is False
    app.handle_input("/tools ask")
    assert app._tool_is_approved("run_pytest") is False


def _peer_app(tmp_path: Path, **kwargs):
    app, transport, buf = _make_test_app(tmp_path, **kwargs)
    transport.vmid = 252
    return app, transport, transport.clone_for_vm(253), buf


@pytest.mark.parametrize("kind", ["dotdot", "absolute"])
def test_peer_loop_refuses_read_outside_workspace(tmp_path: Path, kind: str) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")
    app, _t, peer, _ = _peer_app(work)
    target = "../secret.txt" if kind == "dotdot" else str(tmp_path / "secret.txt").replace("\\", "/")
    peer.canned_responses = [_tool_call_text("read_file", path=target), "final"]
    app._tool_peer_query("coder", "read secret")
    assert any("Refused" in line for line in peer.sent_lines)
    assert not any("TOP_SECRET" in line for line in peer.sent_lines)


def test_peer_run_pytest_with_empty_path_runs_when_approved_and_asks_otherwise(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "test_ok.py").write_text("def test_ok():\n    assert 1\n", encoding="utf-8")
    call = '<tool_call>{"name":"run_pytest","arguments":{}}</tool_call>'

    app, _t, peer, _ = _peer_app(tmp_path, auto_approve=True)
    peer.canned_responses = [call, "final"]
    app._tool_peer_query("coder", "run tests")
    assert "[run_pytest ok]" in peer.sent_lines[-1]
    assert "1 passed" in peer.sent_lines[-1]

    # not approved + confirmation answered "no" -> refused, nothing executed
    app2, _t2, peer2, _ = _peer_app(tmp_path)
    app2._active_confirm_fn = lambda _c: "n"
    peer2.canned_responses = [call, "final"]
    app2._tool_peer_query("coder", "run tests")
    assert "[run_pytest error] Denied by user" in peer2.sent_lines[-1]


def test_ask_vm_refuses_self_target(tmp_path: Path) -> None:
    app, transport, _ = _make_test_app(tmp_path)
    transport.vmid = 253
    res = app.tool_executor.execute(_call("ask_vm", target="coder", prompt="hello"))
    assert res.ok is False
    assert "aktivní VM 253" in res.output


def test_run_pytest_timeout_kills_process_tree_and_returns_promptly(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "test_hang.py").write_text(
        "import subprocess, sys, time\n"
        "def test_hang():\n"
        "    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "    time.sleep(60)\n",
        encoding="utf-8",
    )
    ex = ToolExecutor(cwd=tmp_path, pytest_timeout=3)
    t0 = time.monotonic()
    res = ex.execute(_call("run_pytest", path="test_hang.py"))
    elapsed = time.monotonic() - t0
    assert res.ok is False
    assert "timed out" in res.output
    assert elapsed < 20


def test_run_pytest_reports_missing_pytest(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "scratch").mkdir()
    real = tools_mod.importlib.util.find_spec
    monkeypatch.setattr(
        tools_mod.importlib.util, "find_spec", lambda name, *a, **k: None if name == "pytest" else real(name, *a, **k)
    )
    res = ToolExecutor(cwd=tmp_path).execute(_call("run_pytest"))
    assert res.ok is False
    assert "pytest není nainstalován" in res.output


def test_search_text_stops_early_and_skips_heavy_dirs(tmp_path: Path, monkeypatch) -> None:
    for i in range(10):
        (tmp_path / f"f{i}.txt").write_text("needle\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "skip.txt").write_text("needle\n", encoding="utf-8")
    ex = ToolExecutor(cwd=tmp_path, max_result_bytes=2000)

    full = ex.execute(_call("search_text", path=".", pattern="needle"))
    assert "files=10]" in full.output
    assert "předčasně" not in full.output

    monkeypatch.setattr(tools_mod, "_MAX_SEARCH_FILES", 3)
    capped = ex.execute(_call("search_text", path=".", pattern="needle"))
    assert "files=3]" in capped.output
    assert "předčasně ukončeno" in capped.output

    monkeypatch.setattr(tools_mod, "_MAX_SEARCH_FILES", 5000)
    ex.search_seconds = -1.0
    timed = ex.execute(_call("search_text", path=".", pattern="needle"))
    assert "předčasně ukončeno" in timed.output


def test_read_file_stops_at_byte_cap(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "big.txt").write_text("0123456789\n" * 100, encoding="utf-8")
    monkeypatch.setattr(tools_mod, "_MAX_READ_BYTES", 100)
    res = ToolExecutor(cwd=tmp_path, max_result_bytes=5000).execute(_call("read_file", path="big.txt"))
    assert res.ok is True
    assert res.truncated is True
    assert "truncated>100" in res.output
    assert len(res.output.encode("utf-8")) < 300


def test_print_tool_result_strips_control_characters_but_model_text_unchanged(tmp_path: Path) -> None:
    app, _t, buf = _make_test_app(tmp_path)
    res = ToolResult(name="powershell", ok=True, output="a\x1b[31mred\x1b[0m\x07b\nc")
    app._print_tool_result(res)
    printed = buf.getvalue()
    assert "\x1b" not in printed and "\x07" not in printed
    assert "a[31mred[0mb" in printed
    assert "\x1b" in res.output


# ---- security follow-ups: junctions, bounded runs, ReDoS, caps, UNC, trio --------------

import os
import subprocess
import sys

_BS = chr(92)


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@pytest.mark.skipif(os.name != "nt", reason="NTFS junction")
def test_search_text_does_not_follow_junctions_out_of_workspace(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("TOP_SECRET needle\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    (work / "ok.txt").write_text("needle here\n", encoding="utf-8")
    made = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(work / "jn"), str(outside)], capture_output=True
    )
    if made.returncode != 0 or not (work / "jn").exists():
        pytest.skip("cannot create junction")
    ex = ToolExecutor(cwd=work, max_result_bytes=4000)
    res = ex.execute(_call("search_text", path=".", pattern="needle"))
    assert res.ok is True
    assert "TOP_SECRET" not in res.output
    assert "jn/" not in res.output
    assert "files=1]" in res.output


def test_run_bounded_returns_despite_orphaned_grandchild_holding_stdout(tmp_path: Path) -> None:
    pid_file = tmp_path / "sleeper.pid"
    inter = (
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(40)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
    )
    child = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {inter!r}]).wait()\n"
        "time.sleep(60)\n"
    )
    t0 = time.monotonic()
    code, _out, _err, timed_out = tools_mod.run_bounded(
        [sys.executable, "-c", child], cwd=tmp_path, timeout=2
    )
    elapsed = time.monotonic() - t0
    assert timed_out is True
    assert elapsed < 10
    if os.name == "nt" and pid_file.exists():
        pid = int(pid_file.read_text())
        deadline = time.monotonic() + 5
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not _pid_alive(pid)


def test_run_bounded_caps_output_and_marks_truncation(tmp_path: Path) -> None:
    code, out, _err, timed_out = tools_mod.run_bounded(
        [sys.executable, "-c", "import sys; sys.stdout.write('x' * 3000000 + 'END')"],
        cwd=tmp_path,
        timeout=20,
    )
    assert timed_out is False and code == 0
    assert out.endswith("END")
    assert "zkrácen" in out
    assert len(out) < 1024 * 1024 + 100


def test_search_text_regex_redos_is_bounded(tmp_path: Path) -> None:
    (tmp_path / "evil.txt").write_text("a" * 40 + "b\n", encoding="utf-8")
    ex = ToolExecutor(cwd=tmp_path)
    ex.search_seconds = 1.0
    t0 = time.monotonic()
    res = ex.execute(_call("search_text", path="evil.txt", pattern="(a+)+$"))
    assert time.monotonic() - t0 < 10
    assert res.ok is False
    assert "hledání překročilo časový limit" in res.output


def test_search_text_single_file_reads_only_capped_bytes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tools_mod, "_MAX_SEARCH_FILE_BYTES", 100)
    (tmp_path / "big.txt").write_text("x" * 100 + "\nneedle\n", encoding="utf-8")
    res = ToolExecutor(cwd=tmp_path).execute(_call("search_text", path="big.txt", pattern="needle"))
    assert res.ok is True
    assert "matches=0" in res.output
    assert "neúplné" in res.output


def test_read_file_single_huge_line_is_capped(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tools_mod, "_MAX_READ_BYTES", 1000)
    (tmp_path / "one.txt").write_text("y" * 50000, encoding="utf-8")
    res = ToolExecutor(cwd=tmp_path, max_result_bytes=5000).execute(_call("read_file", path="one.txt"))
    assert res.ok is True
    assert res.truncated is True
    assert "truncated>1000" in res.output
    assert "y" * 1001 not in res.output


def test_ask_vm_attachment_is_read_with_cap(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tools_mod, "_MAX_READ_BYTES", 50)
    (tmp_path / "big.txt").write_text("z" * 5000, encoding="utf-8")
    seen: list[str] = []
    ex = ToolExecutor(cwd=tmp_path, peer_query_fn=lambda t, p: seen.append(p) or "ok")
    res = ex.execute(_call("ask_vm", target="coder", prompt="hi", files=["big.txt"]))
    assert res.ok is True
    assert "z" * 51 not in seen[0]


@pytest.mark.parametrize("form", ["backslash", "slash", "device", "dot", "nul"])
def test_unc_device_and_nul_paths_are_refused_without_touching_fs(tmp_path: Path, monkeypatch, form: str) -> None:
    raw = {
        "backslash": _BS * 2 + "attacker-host" + _BS + "share" + _BS + "x.txt",
        "slash": "//attacker-host/share/x.txt",
        "device": _BS * 2 + "?" + _BS + "C:" + _BS + "Windows" + _BS + "win.ini",
        "dot": _BS * 2 + "." + _BS + "PhysicalDrive0",
        "nul": "a" + chr(0) + "b.txt",
    }[form]

    def boom(self, *a, **k):  # any resolve() would mean the filesystem was touched
        raise AssertionError("resolve() called")

    monkeypatch.setattr(Path, "resolve", boom)
    ex = ToolExecutor.__new__(ToolExecutor)
    ex.cwd = tmp_path
    ex.scratch_root = tmp_path / "scratch"
    ex.max_result_bytes = 760
    ex.peer_query_fn = None
    ex.max_peer_prompt_bytes = 1000
    ex.pytest_timeout = 5
    ex.search_seconds = 1.0
    for name in ("read_file", "write_file", "list_dir", "search_text", "run_pytest"):
        args = {"path": raw, "content": "x", "pattern": "p"}
        call = _call(name, **args)
        ex.needs_confirmation(call)  # must not raise
        res = ex.execute(call)
        assert res.ok is False
        if form != "nul":
            assert "síťové a device cesty nejsou povoleny" in res.output
    assert ex.is_in_workspace(raw) is False
    assert ex.is_in_scratch(raw) is False


def test_pytest_target_shows_resolved_path_and_confirm_label(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "test_ok.py").write_text("def test_ok():\n    assert 1\n", encoding="utf-8")
    app, _t, _b = _make_test_app(tmp_path)
    assert app.tool_executor.pytest_target("test_ok.py") == (scratch / "test_ok.py").resolve()
    label = app._confirm_label(_call("run_pytest", path="test_ok.py"))
    assert str((scratch / "test_ok.py").resolve()) in label


def test_trio_active_peer_loop_runs_pytest_in_scratch_without_prompt(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "test_ok.py").write_text("def test_ok():\n    assert 1\n", encoding="utf-8")
    call = '<tool_call>{"name":"run_pytest","arguments":{}}</tool_call>'

    app, _t, peer, _ = _peer_app(tmp_path)

    def must_not_ask(_c):
        raise AssertionError("confirmation must not be requested under /trio")

    app._active_confirm_fn = must_not_ask
    app._trio_active = True
    peer.canned_responses = [call, "final"]
    app._tool_peer_query("coder", "run tests")
    assert "[run_pytest ok]" in peer.sent_lines[-1]

    # outside trio the same call still asks (and "n" denies)
    app2, _t2, peer2, _ = _peer_app(tmp_path)
    asked: list[str] = []
    app2._active_confirm_fn = lambda c: asked.append(c.name) or "n"
    peer2.canned_responses = [call, "final"]
    app2._tool_peer_query("coder", "run tests")
    assert asked == ["run_pytest"]
    assert "Denied by user" in peer2.sent_lines[-1]


def test_run_trio_sets_flag_only_for_the_pipeline(tmp_path: Path, monkeypatch) -> None:
    import aios_cli.app as app_mod

    app, _t, _b = _make_test_app(tmp_path)
    seen: list[bool] = []

    class FakePipeline:
        def __init__(self, a) -> None:
            self.a = a

        def run(self, task):
            seen.append(self.a._trio_active)
            raise RuntimeError("stop")

    monkeypatch.setattr(app_mod, "TrioPipeline", FakePipeline)
    assert app.run_trio_once("task") == 1
    assert seen == [True]
    assert app._trio_active is False


def test_confirm_tool_call_treats_eof_on_stdin_as_no(tmp_path: Path, monkeypatch) -> None:
    app, _t, _b = _make_test_app(tmp_path)

    def eof(_prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert app._confirm_tool_call(_call("run_pytest")) is False


def test_tool_loop_resets_active_confirm_fn_even_on_error(tmp_path: Path, monkeypatch) -> None:
    app, _t, _b = _make_test_app(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(app, "_run_tool_loop_inner", boom)
    with pytest.raises(RuntimeError):
        app._run_tool_loop(None, "", confirm_tool_fn=lambda c: "y")
    assert app._active_confirm_fn is None
