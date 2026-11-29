"""Tests for `search_text` tool and the multi-round agentic workflow."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

from rich.console import Console

from aios_cli.__main__ import build_parser
from aios_cli.app import AiosReplApp
from aios_cli.tools import ToolCall, ToolExecutor, ToolResult, parse_tool_calls
from aios_cli.transport import MockTransport
from aios_cli.workflow import (
    TaskHints,
    build_llm_sanity_prompt,
    build_retry_prompt,
    detect_task_hints,
    deterministic_sanity_check,
    parse_llm_sanity_verdict,
)


def _make_workflow_app(tmp_path: Path, **kwargs) -> tuple[AiosReplApp, MockTransport, StringIO]:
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


def test_search_text_on_file_and_aliases(tmp_path: Path) -> None:
    readme = tmp_path / "README_CZ.md"
    readme.write_text(
        "AIOS běží na bare-metal QEMU.\nDruhý řádek má slovo AIOS dvakrát: aios.\n",
        encoding="utf-8",
    )
    executor = ToolExecutor(cwd=tmp_path)

    # Zero matches
    none_res = executor.execute(
        ToolCall(name="search_text", arguments={"path": "README_CZ.md", "pattern": "houba"})
    )
    assert none_res.ok is True
    assert "[search path=README_CZ.md pattern='houba' matches=0 lines=0 files=0]" in none_res.output
    assert "(no matches)" in none_res.output

    # Exact count (case-insensitive)
    hit_res = executor.execute(
        ToolCall(name="search_text", arguments={"path": "README_CZ.md", "pattern": "AIOS"})
    )
    assert hit_res.ok is True
    assert "[search path=README_CZ.md pattern='AIOS' matches=3 lines=2 files=1]" in hit_res.output
    assert "1: AIOS běží na bare-metal QEMU." in hit_res.output
    assert "2: Druhý řádek má slovo AIOS dvakrát: aios." in hit_res.output

    # Invalid regex falls back to literal escaped search
    (tmp_path / "regex.txt").write_text("value [abc is here\n", encoding="utf-8")
    fallback_res = executor.execute(
        ToolCall(name="search_text", arguments={"path": "regex.txt", "pattern": "[abc"})
    )
    assert fallback_res.ok is True
    assert "matches=1 lines=1 files=1" in fallback_res.output

    # Missing file and empty pattern
    missing_res = executor.execute(
        ToolCall(name="search_text", arguments={"path": "nope.txt", "pattern": "x"})
    )
    assert missing_res.ok is False
    assert "Path not found" in missing_res.output

    empty_pat = executor.execute(ToolCall(name="search_text", arguments={"path": "README_CZ.md", "pattern": ""}))
    assert empty_pat.ok is False
    assert "Missing required 'pattern' argument" in empty_pat.output

    # Argument aliases
    for alias in ("query", "word", "needle", "keyword"):
        parsed = parse_tool_calls(
            f'<tool_call>{{"name":"search_text","arguments":{{"path":"README_CZ.md","{alias}":"AIOS"}}}}</tool_call>'
        )
        assert len(parsed) == 1
        assert parsed[0].arguments == {"path": "README_CZ.md", "pattern": "AIOS"}


def test_search_text_on_directory_skips_ignored_dirs_and_huge_files(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("hello target\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("target inside git\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("target inside venv\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.pyc").write_text("target pycache\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("target node\n", encoding="utf-8")
    # >2 MB file should be skipped
    (tmp_path / "huge.txt").write_bytes(b"target\n" * 400_000)

    executor = ToolExecutor(cwd=tmp_path)
    res = executor.execute(ToolCall(name="search_text", arguments={"path": ".", "pattern": "target"}))
    assert res.ok is True
    assert "matches=1 lines=1 files=1" in res.output
    assert "src/main.py: 1: hello target" in res.output


def test_detect_task_hints_cz_and_en(tmp_path: Path) -> None:
    (tmp_path / "README_CZ.md").write_text("obsah", encoding="utf-8")
    (tmp_path / ".git").mkdir()

    h_search = detect_task_hints(
        "Kolikrát se v souboru README_CZ.md vyskytuje slovo houba?", tmp_path
    )
    assert h_search.needs_tool is True
    assert "README_CZ.md" in h_search.referenced_files
    assert "search_text" in h_search.suggested_tool_hint

    h_lines = detect_task_hints("kolik řádků má README_CZ.md?", tmp_path)
    assert h_lines.needs_tool is True
    assert "README_CZ.md" in h_lines.referenced_files
    assert "powershell" in h_lines.suggested_tool_hint or "read_file" in h_lines.suggested_tool_hint

    h_write = detect_task_hints("vytvoř soubor poznamky.txt", tmp_path)
    assert h_write.needs_tool is True
    assert "write_file" in h_write.suggested_tool_hint

    h_list = detect_task_hints("list files in project", tmp_path)
    assert h_list.needs_tool is True
    assert "list_dir" in h_list.suggested_tool_hint

    h_ps = detect_task_hints("spusť příkaz Get-Date", tmp_path)
    assert h_ps.needs_tool is True
    assert "powershell" in h_ps.suggested_tool_hint

    h_file_only = detect_task_hints("Shrň mi README_CZ.md", tmp_path)
    assert h_file_only.needs_tool is True
    assert h_file_only.referenced_files == ["README_CZ.md"]
    assert "read_file" in h_file_only.suggested_tool_hint

    h_chat = detect_task_hints("What is 2+2?", tmp_path)
    assert h_chat.needs_tool is False
    assert h_chat.referenced_files == []
    assert h_chat.suggested_tool_hint == ""

    # .git directory name is never treated as referenced file
    h_git = detect_task_hints("What is .git?", tmp_path)
    assert h_git.referenced_files == []


def test_deterministic_sanity_check() -> None:
    hints_tool = TaskHints(needs_tool=True, referenced_files=["a.txt"], suggested_tool_hint="Hint: use read_file(path).")
    hints_chat = TaskHints(needs_tool=False, referenced_files=[], suggested_tool_hint="")
    sample_tool = [(ToolCall(name="search_text", arguments={"path": "a.txt", "pattern": "x"}), ToolResult(name="search_text", ok=True, output="matches=0"))]

    assert deterministic_sanity_check("p", "TOOL_RESULT (read_file, ok): x", sample_tool, hints_tool) == (
        False,
        "fabricated tool output",
    )
    assert deterministic_sanity_check("p", "<tool_response>[ok]", sample_tool, hints_tool) == (
        False,
        "fabricated tool output",
    )
    assert deterministic_sanity_check("p", 'Here: <tool_call>{"name":"read_file"}', sample_tool, hints_tool) == (
        False,
        "unexecuted tool_call in answer",
    )
    assert deterministic_sanity_check("Kolik řádků má a.txt?", "Kolik řádků má a.txt?", sample_tool, hints_tool) == (
        False,
        "echoed user question",
    )
    assert deterministic_sanity_check(
        "Napiš haiku",
        "Retry 2: Previous attempt failed",
        [],
        hints_chat,
        sent_prompt="Retry 2: Previous attempt failed",
    ) == (
        False,
        "echoed prompt",
    )
    assert deterministic_sanity_check("p", "Probably 5.", [], hints_tool) == (
        False,
        "missing required tool call",
    )
    assert deterministic_sanity_check("p", "   ", sample_tool, hints_tool) == (
        False,
        "empty answer",
    )
    err_tool = [(ToolCall(name="search_text", arguments={"path": "a.txt"}), ToolResult(name="search_text", ok=False, output="Error: Missing required 'pattern' argument"))]
    ok_err, reason_err = deterministic_sanity_check("p", "Failed.", err_tool, hints_tool)
    assert ok_err is False
    assert reason_err.startswith("tool error:")

    assert deterministic_sanity_check("What is 2+2?", "4", [], hints_chat) == (True, "ok")
    assert deterministic_sanity_check("p", "Count is 0.", sample_tool, hints_tool) == (True, "ok")


def test_llm_sanity_prompt_and_verdict_parsing() -> None:
    prompt = build_llm_sanity_prompt(
        "Příliš žluťoučký " * 30,
        "search_text(ok): " + ("řádek 🚀 " * 50),
        "Odpověď je " + ("dlouhá " * 50),
    )
    assert "\n" not in prompt
    assert len(prompt.encode("utf-8")) <= 600
    assert "Reply ONLY: OK or RETRY: <short reason>." in prompt

    assert parse_llm_sanity_verdict("OK") == (True, "OK")
    assert parse_llm_sanity_verdict("<think>Checking...</think>\nOK") == (True, "OK")
    assert parse_llm_sanity_verdict("RETRY: wrong count") == (False, "wrong count")
    assert parse_llm_sanity_verdict("<think>Mismatch!</think>\nRETRY: number does not match") == (
        False,
        "number does not match",
    )
    assert parse_llm_sanity_verdict("RETRY") == (False, "sanity check requested retry")

    retry_line = build_retry_prompt(
        "Kolikrát?\nřádek",
        "fabricated tool output",
        TaskHints(needs_tool=True, referenced_files=[], suggested_tool_hint="Hint: use search_text(path,pattern)."),
        2,
    )
    assert "\n" not in retry_line
    assert not retry_line.startswith("Retry ")
    assert retry_line.startswith("Correction (fabricated tool output):")

    write_retry = build_retry_prompt(
        "Napiš haiku a zapiš ho do haiku.txt",
        "missing required tool call",
        TaskHints(
            needs_tool=True,
            referenced_files=[],
            suggested_tool_hint="Hint: use write_file(path,content).",
            target_tool="write_file",
            target_file="haiku.txt",
        ),
        2,
        previous_answer="Listí padá tmou\nStudený vítr vane\nPodzim usíná",
    )
    assert "Save the text above to haiku.txt now." in write_retry
    assert '"path": "haiku.txt"' in write_retry


def test_workflow_catches_hallucinated_tool_result_and_retries(tmp_path: Path) -> None:
    (tmp_path / "README_CZ.md").write_text("AIOS bare-metal kernel\n", encoding="utf-8")
    app, transport, buf = _make_workflow_app(tmp_path, workflow_mode="on", max_retries=3)

    transport.canned_responses = [
        # Attempt 1: hallucinates tool output without emitting <tool_call>
        "TOOL_RESULT (read_file, ok): README_CZ.md (5666 B)",
        # Attempt 2: properly emits <tool_call> search_text
        '<tool_call>{"name":"search_text","arguments":{"path":"README_CZ.md","pattern":"houba"}}</tool_call>',
        # Attempt 2 final answer after tool_response
        "Slovo houba se v souboru README_CZ.md vyskytuje 0krát.",
        # Attempt 2 LLM sanity check
        "OK",
    ]

    result = app.send_and_render("Kolikrát se v souboru README_CZ.md vyskytuje slovo houba?")
    assert result is not None
    assert "0krát" in result.answer
    assert len(transport.sent_lines) == 5
    assert transport.sent_lines[1] == "/clear"
    assert transport.sent_lines[2].startswith("Local tools:")
    assert "Correction (fabricated tool output):" in transport.sent_lines[2]
    assert "<tool_response>[search_text ok]" in transport.sent_lines[3]
    assert "matches=0" in transport.sent_lines[3]
    assert transport.sent_lines[4].startswith("Sanity check:")
    output = buf.getvalue()
    assert "Pokus 1/3 neprošel" in output
    assert "Sanity check: OK" in output


def test_workflow_llm_sanity_retry_up_to_max_retries(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    app, transport, buf = _make_workflow_app(tmp_path, workflow_mode="on", max_retries=3)

    transport.canned_responses = [
        # Attempt 1
        '<tool_call>{"name":"search_text","arguments":{"path":"notes.txt","pattern":"alpha"}}</tool_call>',
        "There are 99 matches.",
        "RETRY: wrong number",
        # Attempt 2
        '<tool_call>{"name":"search_text","arguments":{"path":"notes.txt","pattern":"alpha"}}</tool_call>',
        "There are 5 matches.",
        "RETRY: still wrong number",
        # Attempt 3
        '<tool_call>{"name":"search_text","arguments":{"path":"notes.txt","pattern":"alpha"}}</tool_call>',
        "There is 1 match.",
        "OK",
    ]

    result = app.send_and_render("How many times does alpha appear in notes.txt?")
    assert result is not None
    assert result.answer == "There is 1 match."
    assert len(transport.sent_lines) == 9
    assert "Correction (wrong number):" in transport.sent_lines[3]
    assert "Correction (still wrong number):" in transport.sent_lines[6]
    output = buf.getvalue()
    assert "Sanity check: RETRY (wrong number)" in output
    assert "Sanity check: OK" in output


def test_workflow_auto_clear_when_ctx_over_1100_before_retry(tmp_path: Path) -> None:
    (tmp_path / "data.txt").write_text("abc\n", encoding="utf-8")
    app, transport, _ = _make_workflow_app(tmp_path, workflow_mode="on", max_retries=2)
    transport.ctx_used = 1150

    transport.canned_responses = [
        # Attempt 1 misses required tool call; MockTransport increments ctx_used > 1100
        "I guess 3 times.",
        # Attempt 2 after auto /clear (primer should be re-sent!)
        '<tool_call>{"name":"search_text","arguments":{"path":"data.txt","pattern":"abc"}}</tool_call>',
        "1 match.",
        "OK",
    ]

    result = app.send_and_render("Search data.txt for abc")
    assert result is not None
    assert result.answer == "1 match."
    # Sent lines: [attempt1, "/clear", attempt2 (re-primed), tool_response, sanity_check]
    assert transport.sent_lines[1] == "/clear"
    assert "Local tools:" in transport.sent_lines[2]
    assert "Call search_text now" in transport.sent_lines[2]


def test_workflow_pure_chat_does_not_inject_tool_primer(tmp_path: Path) -> None:
    app, transport, _ = _make_workflow_app(tmp_path, workflow_mode="on")
    transport.canned_responses = ["Kytka!", "Podzim tiše usíná."]

    res1 = app.send_and_render("řekni kytka")
    res2 = app.send_and_render("Napiš haiku o tom jak umírá podzim")
    assert res1 is not None and res1.answer == "Kytka!"
    assert res2 is not None and res2.answer == "Podzim tiše usíná."
    assert transport.sent_lines == ["řekni kytka", "Napiš haiku o tom jak umírá podzim"]
    assert app.tools_primed is False


def test_workflow_clears_kv_cache_on_poisoned_tool_call_placeholder(tmp_path: Path) -> None:
    (tmp_path / "pokus.txt").write_text("obsah", encoding="utf-8")
    app, transport, _ = _make_workflow_app(tmp_path, workflow_mode="on", max_retries=2)
    transport.ctx_used = 150
    transport.canned_responses = [
        '<tool_call>{"name":"TOOL","arguments":{}}</tool_call>',
        '<tool_call>{"name":"read_file","arguments":{"path":"pokus.txt"}}</tool_call>',
        "Soubor obsahuje: obsah",
        "OK",
    ]

    result = app.send_and_render("Přečti pokus.txt")
    assert result is not None
    assert result.answer == "Soubor obsahuje: obsah"
    assert transport.sent_lines[1] == "/clear"
    assert "Local tools:" in transport.sent_lines[2]
    assert "Correction (unexecuted tool_call in answer):" in transport.sent_lines[2]


def test_workflow_compose_then_write_file_two_step(tmp_path: Path) -> None:
    app, transport, _ = _make_workflow_app(tmp_path, workflow_mode="on", auto_approve=True, max_retries=3)
    transport.canned_responses = [
        # Attempt 1: model writes the haiku in prose without calling write_file
        "Listí padá tmou\nStudený vítr vane\nPodzim usíná",
        # Attempt 2: direct save imperative -> model calls write_file preserving newlines
        '<tool_call>{"name":"write_file","arguments":{"path":"haiku.txt","content":"Listí padá tmou\\nStudený vítr vane\\nPodzim usíná"}}</tool_call>',
        "Haiku bylo uloženo do haiku.txt.",
        "OK",
    ]

    result = app.send_and_render(
        "Napiš haiku, česky. Dle pravidel Haiku, o tom jak umírá podzim a zapiš ho do souboru haiku.txt"
    )
    assert result is not None
    assert "haiku.txt" in result.answer
    assert "/clear" not in transport.sent_lines
    assert "Save the text above to haiku.txt now." in transport.sent_lines[1]
    saved = (tmp_path / "haiku.txt").read_text(encoding="utf-8")
    assert saved.splitlines() == ["Listí padá tmou", "Studený vítr vane", "Podzim usíná"]


def test_workflow_command_toolbar_status_and_cli_flags(tmp_path: Path) -> None:
    app, _, buf = _make_workflow_app(tmp_path)
    assert app.workflow_mode == "on"
    assert app.max_retries == 3

    assert app.handle_input("/workflow status") is True
    assert "Workflow: ON" in buf.getvalue()

    assert app.handle_input("/workflow fast") is True
    assert app.workflow_mode == "fast"
    assert "WF:FAST" in app._bottom_toolbar("").value

    assert app.handle_input("/status") is True
    assert "WF:FAST" in buf.getvalue()

    assert app.handle_input("/workflow off") is True
    assert app.workflow_mode == "off"
    assert "WF:OFF" in app._bottom_toolbar("").value

    parser = build_parser()
    args = parser.parse_args(["--mock", "--workflow", "fast", "--max-retries", "5"])
    assert args.workflow == "fast"
    assert args.max_retries == 5


def test_workflow_auto_clear_scales_with_large_ctx_max(tmp_path: Path) -> None:
    (tmp_path / "data.txt").write_text("abc\n", encoding="utf-8")
    app, transport, _ = _make_workflow_app(tmp_path, workflow_mode="on", max_retries=2)
    transport.ctx_max = 40960
    transport.ctx_used = 2000
    app.ctx_max = 40960
    app.ctx_used = 2000
    transport.canned_responses = [
        "Guessing.",
        '<tool_call>{"name":"search_text","arguments":{"path":"data.txt","pattern":"abc"}}</tool_call>',
        "1 match.",
        "OK",
    ]
    res = app.send_and_render("Search data.txt for abc")
    assert res is not None
    assert res.answer == "1 match."
    assert "/clear" not in transport.sent_lines

    app2, transport2, _ = _make_workflow_app(tmp_path, workflow_mode="on", max_retries=2)
    transport2.ctx_max = 40960
    transport2.ctx_used = 23000
    app2.ctx_max = 40960
    app2.ctx_used = 23000
    transport2.canned_responses = [
        "Guessing.",
        '<tool_call>{"name":"search_text","arguments":{"path":"data.txt","pattern":"abc"}}</tool_call>',
        "1 match.",
        "OK",
    ]
    res2 = app2.send_and_render("Search data.txt for abc")
    assert res2 is not None
    assert "/clear" in transport2.sent_lines


def test_workflow_delegation_intent_without_false_positives(tmp_path: Path) -> None:
    h_coop = detect_task_hints("Zeptej se coder jak napsat quicksort", tmp_path)
    assert h_coop.needs_tool is True
    assert h_coop.target_tool == "ask_vm"
    assert "ask_vm" in h_coop.suggested_tool_hint

    h_disabled = detect_task_hints("Zeptej se coder jak napsat quicksort", tmp_path, coop_enabled=False)
    assert h_disabled.needs_tool is False

    h_normal_code = detect_task_hints("Napiš quicksort v Pythonu", tmp_path)
    assert h_normal_code.needs_tool is False

    retry_ask = build_retry_prompt(
        "Zeptej se coder na quicksort",
        "missing required tool call",
        h_coop,
        2,
    )
    assert "Call ask_vm now" in retry_ask
