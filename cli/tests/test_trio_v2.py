"""Tests for Milestone 1 (Wave 1.1): shared scratch workspace, run_pytest, and scoped auto-approve."""

from __future__ import annotations

import re
from io import StringIO
from pathlib import Path

from rich.console import Console

from aios_cli.app import AiosReplApp
from aios_cli.scratch import ScratchManager, file_link_markup
from aios_cli.tools import ToolCall, ToolExecutor
from aios_cli.transport import MockTransport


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


def test_scratch_manager_lazy_slugify_and_collisions(tmp_path: Path, monkeypatch) -> None:
    scratch_root = tmp_path / "scratch"
    mgr = ScratchManager(scratch_root)
    assert not scratch_root.exists()
    assert mgr.list_runs() == []
    assert mgr.clean() == 0
    assert mgr.read_notes() == ""

    assert ScratchManager.slugify("Příliš žluťoučký kůň úpěl!") == "prilis_zlutoucky_kun_upel"
    assert ScratchManager.slugify("a" * 10 + "_" + "b" * 30, max_len=12) == "aaaaaaaaaa_b"
    assert ScratchManager.slugify("hello---world", max_len=6) == "hello"
    assert ScratchManager.slugify("!!! ???") == "task"

    class _FrozenDatetime:
        @classmethod
        def now(cls):
            from datetime import datetime

            return datetime(2026, 11, 29, 22, 15, 30)

    monkeypatch.setattr("aios_cli.scratch.datetime", _FrozenDatetime)

    d1 = mgr.create_run_dir("Build Parser!")
    d2 = mgr.create_run_dir("Build Parser!")
    d3 = mgr.create_run_dir("Build Parser!")
    assert d1.name == "20261129_221530_build_parser"
    assert d2.name == "20261129_221530_build_parser_2"
    assert d3.name == "20261129_221530_build_parser_3"
    assert d1.is_dir() and d2.is_dir() and d3.is_dir()


def test_scratch_manager_containment_list_clean_and_notes(tmp_path: Path) -> None:
    mgr = ScratchManager(tmp_path / "scratch")

    assert mgr.is_inside_scratch(tmp_path / "scratch" / "run1" / "new_file.py") is True
    assert mgr.is_inside_scratch(tmp_path / "scratch" / "run1" / ".." / ".." / "escape.py") is False
    assert mgr.is_inside_scratch(tmp_path / "outside.py") is False

    mgr.root.mkdir(parents=True)
    run_old = mgr.root / "20260101_000001_alpha"
    run_new = mgr.root / "20260102_000001_beta"
    run_old.mkdir()
    run_new.mkdir()
    (mgr.root / "stray.txt").write_text("stray", encoding="utf-8")

    assert mgr.list_runs() == [run_new, run_old]

    notes_path = mgr.append_note("Remember edge case")
    assert notes_path == mgr.notes_path
    notes_content = mgr.read_notes()
    assert re.match(r"^- \[\d{4}-\d{2}-\d{2} \d{2}:\d{2}\] Remember edge case\n$", notes_content)

    removed_keep_notes = mgr.clean(keep_notes=True)
    assert removed_keep_notes == 3
    assert mgr.list_runs() == []
    assert not (mgr.root / "stray.txt").exists()
    assert mgr.notes_path.is_file()

    removed_all = mgr.clean(keep_notes=False)
    assert removed_all == 1
    assert not mgr.notes_path.exists()

    mgr.append_note("Second note")
    assert "Second note" in mgr.read_notes()
    mgr.clear_notes()
    assert mgr.read_notes() == ""


def test_file_link_markup(tmp_path: Path) -> None:
    target = tmp_path / "scratch" / "sol [v1].py"
    markup = file_link_markup(target)
    assert markup.startswith("[link=file:///")
    assert "sol%20%5Bv1%5D.py]" in markup or "sol%20[v1].py]" in markup
    assert "\\" not in markup.split("]", 1)[0]
    assert markup.endswith(r"sol \[v1].py[/link]") or markup.endswith(r"sol \[v1\].py[/link]")

    custom = file_link_markup(target, label="open [here]")
    assert custom.startswith(f"[link={target.resolve().as_uri()}]")
    assert custom.endswith("[/link]")
    assert r"\[here" in custom


def test_tool_executor_run_pytest_sandbox_and_pythonpath(tmp_path: Path) -> None:
    scratch_run = tmp_path / "scratch" / "20261129_demo"
    scratch_run.mkdir(parents=True)
    (scratch_run / "solution.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (scratch_run / "test_solution.py").write_text(
        "from solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    outside_test = tmp_path / "test_outside.py"
    outside_test.write_text("def test_nope():\n    assert True\n", encoding="utf-8")

    executor = ToolExecutor(cwd=tmp_path)

    # Pass using path relative to cwd
    res_ok = executor.execute(ToolCall(name="run_pytest", arguments={"path": "scratch/20261129_demo/test_solution.py"}))
    assert res_ok.ok is True
    assert "1 passed" in res_ok.output

    # Pass using path relative to scratch_root
    res_rel_scratch = executor.execute(ToolCall(name="run_pytest", arguments={"path": "20261129_demo"}))
    assert res_rel_scratch.ok is True
    assert "1 passed" in res_rel_scratch.output

    # Failing test inside scratch
    (scratch_run / "test_fail.py").write_text("def test_bad():\n    assert 1 == 2\n", encoding="utf-8")
    res_fail = executor.execute(ToolCall(name="run_pytest", arguments={"path": "scratch/20261129_demo/test_fail.py"}))
    assert res_fail.ok is False
    assert "1 failed" in res_fail.output

    # Missing file inside scratch
    res_missing = executor.execute(ToolCall(name="run_pytest", arguments={"path": "scratch/20261129_demo/missing.py"}))
    assert res_missing.ok is False
    assert "not found" in res_missing.output.lower()

    # Refusal checks: traversal, outside relative, outside absolute
    for bad_path in (
        "scratch/../test_outside.py",
        "../test_outside.py",
        "test_outside.py",
        str(outside_test),
    ):
        res_bad = executor.execute(ToolCall(name="run_pytest", arguments={"path": bad_path}))
        assert res_bad.ok is False
        assert "Refused:" in res_bad.output


def test_app_scoped_auto_approve_for_scratch_writes(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    prompts_seen: list[str] = []

    def _confirm(call: ToolCall) -> str:
        prompts_seen.append(call.name)
        return "n"

    # 1. write_file inside scratch/ skips confirmation and renders file link line
    transport.canned_responses = [
        '<tool_call>{"name":"write_file","arguments":{"path":"scratch/demo/sol.py","content":"x = 1\\n"}}</tool_call>',
        "Saved in scratch.",
    ]
    res = app.send_and_render("Write scratch file", confirm_tool_fn=_confirm)
    assert res is not None
    assert prompts_seen == []
    assert (tmp_path / "scratch" / "demo" / "sol.py").read_text(encoding="utf-8") == "x = 1\n"
    assert "sol.py" in buf.getvalue()

    # 2. write_file outside scratch/ still requires confirmation
    transport.canned_responses = [
        '<tool_call>{"name":"write_file","arguments":{"path":"outside.txt","content":"nope"}}</tool_call>',
        "Denied outside.",
    ]
    app.send_and_render("Write outside", confirm_tool_fn=_confirm)
    assert prompts_seen == ["write_file"]
    assert not (tmp_path / "outside.txt").exists()

    # 3. powershell ALWAYS requires confirmation unless auto_approve=True
    transport.canned_responses = [
        '<tool_call>{"name":"powershell","arguments":{"command":"Write-Output scratch"}}</tool_call>',
        "Denied ps.",
    ]
    app.send_and_render("Run ps", confirm_tool_fn=_confirm)
    assert prompts_seen == ["write_file", "powershell"]


def test_app_scratch_and_notes_repl_commands_and_cwd_sync(tmp_path: Path) -> None:
    app, _transport, buf = _make_test_app(tmp_path)

    # Empty states
    assert app.handle_input("/scratch") is True
    assert "prázdný" in buf.getvalue()
    assert app.handle_input("/notes") is True
    assert "prázdné" in buf.getvalue()

    # /scratch path
    assert app.handle_input("/scratch path") is True
    assert str(app.scratch.root) in buf.getvalue()

    # /notes add, show, clear
    assert app.handle_input("/notes add First insight") is True
    assert "notes.md" in buf.getvalue()
    assert app.handle_input("/notes show") is True
    assert "First insight" in buf.getvalue()

    # Create a run dir and list + clean
    run_dir = app.scratch.create_run_dir("My Task")
    assert app.handle_input("/scratch list") is True
    assert run_dir.name in buf.getvalue()

    assert app.handle_input("/scratch clean") is True
    assert app.scratch.list_runs() == []
    assert "First insight" in app.scratch.read_notes()

    assert app.handle_input("/scratch clean all") is True
    assert app.scratch.read_notes() == ""

    assert app.handle_input("/notes add Temp note") is True
    assert app.handle_input("/notes clear") is True
    assert app.scratch.read_notes() == ""

    # /help lists /scratch and /notes
    assert app.handle_input("/help") is True
    help_out = buf.getvalue()
    assert "/scratch" in help_out
    assert "/notes" in help_out

    # /cwd updates scratch and tool_executor.scratch_root
    sub = tmp_path / "other_ws"
    sub.mkdir()
    assert app.handle_input(f"/cwd {sub}") is True
    assert app.cwd == sub.resolve()
    assert app.scratch.root == (sub / "scratch").resolve()
    assert app.tool_executor.scratch_root == app.scratch.root
