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


def test_role_system_prompts_and_vm_short_tags() -> None:
    from aios_cli.vm_registry import (
        DEFAULT_SYSTEM_PROMPT,
        get_default_system_prompt,
        get_vm_short_tag,
    )

    assert get_vm_short_tag(250) == "fast"
    assert get_vm_short_tag(252) == "chat"
    assert get_vm_short_tag(253) == "coder"
    assert get_vm_short_tag(254) == "next"
    assert get_vm_short_tag(255) == "superman"
    assert get_vm_short_tag(999) == "999"

    for vmid in (250, 252, 253, 254, 255):
        prompt = get_default_system_prompt(vmid)
        assert prompt
        assert "\n" not in prompt and "\r" not in prompt
        assert len(prompt.encode("utf-8")) < 420
        assert all(ord(ch) >= 0x20 and ord(ch) != 0x7F for ch in prompt)

    assert get_default_system_prompt(250) == DEFAULT_SYSTEM_PROMPT
    assert get_default_system_prompt(255) == DEFAULT_SYSTEM_PROMPT
    assert get_default_system_prompt(999) == DEFAULT_SYSTEM_PROMPT
    assert "ask_vm" in get_default_system_prompt(252)
    assert "scratch/" in get_default_system_prompt(253)
    assert "math.isqrt" in get_default_system_prompt(254)


def test_ask_vm_files_passing_and_traversal_blocking(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "helper.py").write_text("def sq(x):\n    return x * x\n", encoding="utf-8")
    scratch_run = ws / "scratch" / "demo"
    scratch_run.mkdir(parents=True)
    (scratch_run / "sol.py").write_text("def f(n):\n    return n\n", encoding="utf-8")

    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")

    seen: list[tuple[str, str]] = []

    def _peer(target: str, prompt: str) -> str:
        seen.append((target, prompt))
        return "reviewed"

    executor = ToolExecutor(cwd=ws, peer_query_fn=_peer)

    res = executor.execute(
        ToolCall(
            name="ask_vm",
            arguments={
                "target": "next",
                "prompt": "Review both files",
                "files": ["scratch/demo/sol.py", "helper.py"],
            },
        )
    )
    assert res.ok is True
    assert res.output == "reviewed"
    assert len(seen) == 1
    sent_target, sent_prompt = seen[0]
    assert sent_target == "next"
    assert "[file: scratch/demo/sol.py]\ndef f(n):\n    return n\n\n[/file]" in sent_prompt
    assert "[file: helper.py]\ndef sq(x):\n    return x * x\n\n[/file]" in sent_prompt
    assert sent_prompt.endswith("Review both files")
    assert len(sent_prompt.encode("utf-8")) <= executor.max_peer_prompt_bytes

    # Alias normalization (`paths`) and relative-to-scratch lookup
    res_alias = executor.execute(
        ToolCall(
            name="ask_vm",
            arguments={
                "vm": "next",
                "task": "Check sol",
                "paths": "demo/sol.py",
            },
        )
    )
    assert res_alias.ok is True
    assert "[file: scratch/demo/sol.py]" in seen[-1][1]

    # Traversal and absolute outside path must be blocked
    for bad in ("../secret.txt", "scratch/../../secret.txt", str(outside)):
        res_bad = executor.execute(
            ToolCall(
                name="ask_vm",
                arguments={"target": "next", "prompt": "read secret", "files": [bad]},
            )
        )
        assert res_bad.ok is False
        assert "Refused:" in res_bad.output
        assert "TOP_SECRET" not in res_bad.output


def test_bounded_peer_tool_loop_on_coder_and_routing_header(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    transport.vmid = 252
    coder_peer = transport.clone_for_vm(253)

    # 1. Valid scratch write_file -> run_pytest -> final answer + routing header
    coder_peer.canned_responses = [
        '<tool_call>{"name":"write_file","arguments":{"path":"scratch/t1/mod.py","content":"def dbl(x):\\n    return x * 2\\n"}}</tool_call>',
        '<tool_call>{"name":"write_file","arguments":{"path":"scratch/t1/test_mod.py","content":"from mod import dbl\\n\\ndef test_dbl():\\n    assert dbl(4) == 8\\n"}}</tool_call>',
        '<tool_call>{"name":"run_pytest","arguments":{"path":"scratch/t1/test_mod.py"}}</tool_call>',
        "Implemented dbl in scratch/t1/mod.py and 1 pytest passed.",
    ]
    transport.canned_responses = [
        '<tool_call>{"name":"ask_vm","arguments":{"target":"coder","prompt":"Write dbl and test in scratch/t1"}}</tool_call>',
        "Done: scratch/t1/mod.py passed.",
    ]
    peer_prompts: list[str] = []

    def _peer_confirm(call: ToolCall) -> str:
        peer_prompts.append(call.name)
        return "y"

    res = app.send_and_render("Create dbl", confirm_tool_fn=_peer_confirm)
    assert res is not None
    # peer run_pytest executes model-written code: it must go through the confirmation prompt
    assert peer_prompts == ["run_pytest"]
    assert "scratch/t1/mod.py" in res.answer
    assert (tmp_path / "scratch" / "t1" / "mod.py").is_file()
    assert (tmp_path / "scratch" / "t1" / "test_mod.py").is_file()
    assert "<tool_response>[run_pytest ok]" in coder_peer.sent_lines[-1]
    assert "1 passed" in coder_peer.sent_lines[-1]
    out_text = buf.getvalue()
    assert "252 → 253 (coder)" in out_text

    # 2. Disallowed tools (ask_vm, powershell) & outside-scratch write_file are blocked; max_peer_tool_steps=3 caps loop
    coder_peer.sent_lines.clear()
    coder_peer.canned_responses = [
        '<tool_call>{"name":"ask_vm","arguments":{"target":"next","prompt":"recurse"}}</tool_call>',
        '<tool_call>{"name":"powershell","arguments":{"command":"Write-Output pwn"}}</tool_call>',
        '<tool_call>{"name":"write_file","arguments":{"path":"outside.py","content":"x = 1"}}</tool_call>',
        '<tool_call>{"name":"read_file","arguments":{"path":"scratch/t1/mod.py"}}</tool_call>',
    ]
    reply = app._tool_peer_query("coder", "Try disallowed tools")
    assert "<tool_response>[ask_vm error] Tool 'ask_vm' is not allowed in peer mode</tool_response>" in coder_peer.sent_lines
    assert "<tool_response>[powershell error] Tool 'powershell' is not allowed in peer mode</tool_response>" in coder_peer.sent_lines
    assert "<tool_response>[write_file error] Refused: peer writes allowed only inside scratch/</tool_response>" in coder_peer.sent_lines
    assert not (tmp_path / "outside.py").exists()
    # Initial prompt + 3 tool responses = 4 lines sent (loop stopped at max_peer_tool_steps=3)
    assert len(coder_peer.sent_lines) == 4
    assert "read_file" in reply


def test_is_pure_tool_call_text_and_suppressed_markdown_rule(tmp_path: Path) -> None:
    from aios_cli.markdown_view import is_pure_tool_call_text

    assert is_pure_tool_call_text("") is False
    assert is_pure_tool_call_text("   \n  ") is False
    assert is_pure_tool_call_text('<tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call>') is True
    assert is_pure_tool_call_text('  <tool_call>{"name":"a"}</tool_call>\n<tool_call>{"name":"b"}>') is True
    assert is_pure_tool_call_text('Sure:\n<tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call>') is False
    assert is_pure_tool_call_text("# Heading\n\nBody") is False

    app, transport, buf = _make_test_app(tmp_path, auto_render=True)
    transport.canned_responses = [
        '<tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call>',
        "# Final Answer\n\nAll good.",
    ]
    res = app.send_and_render("List files")
    assert res is not None
    rendered = buf.getvalue()
    # Only the final markdown reply prints the "Markdown" rule, not the pure tool_call turn.
    assert rendered.count("Markdown") == 1
    assert "Final Answer" in rendered


# ---------------------------------------------------------------------------
# Wave 1.3: deterministic /trio pipeline
# ---------------------------------------------------------------------------

import json

from aios_cli import __main__ as cli_main
from aios_cli.trio import (
    TRIO_PROMPT_BYTES,
    extract_python_files_from_response,
    parse_review_verdict,
    review_has_critical_issues,
)

_SOL_OK = "def add(a, b):\n    return a + b\n"
_SOL_BAD = "def add(a, b):\n    return a - b\n"
_TEST = "from solution import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def _write_call(rel: str, name: str, content: str) -> str:
    payload = {"name": "write_file", "arguments": {"path": f"{rel}/{name}", "content": content}}
    return f"<tool_call>{json.dumps(payload)}</tool_call>"


def _run_rel(tmp_path: Path) -> str:
    runs = sorted((tmp_path / "scratch").iterdir())
    return runs[-1].relative_to(tmp_path).as_posix()



def _prime(app, transport, spec_vm_answers, coder_answers_fn):
    """Preload peers; coder answers are built lazily once the run dir name is known."""
    spec_peer = transport.clone_for_vm(254)
    coder_peer = transport.clone_for_vm(253)
    spec_peer.canned_responses = list(spec_vm_answers)
    original = app.scratch.create_run_dir

    def create_and_prime(task: str):
        run_dir = original(task)
        rel = run_dir.relative_to(app.cwd).as_posix()
        coder_peer.canned_responses = coder_answers_fn(rel)
        return run_dir

    app.scratch.create_run_dir = create_and_prime
    return spec_peer, coder_peer


def test_trio_extract_files_and_review_verdict_helpers() -> None:
    labeled = (
        "### solution.py\n```python\ndef f():\n    return 1\n```\n"
        "**test_solution.py**\n```python\nfrom solution import f\n\ndef test_f():\n    assert f() == 1\n```\n"
    )
    files = extract_python_files_from_response(labeled)
    assert set(files) == {"solution.py", "test_solution.py"}
    assert "def f()" in files["solution.py"] and "def test_f" in files["test_solution.py"]

    unlabeled = "```python\ndef g(): return 2\n```\n```python\ndef test_g():\n    pass\n```"
    files2 = extract_python_files_from_response(unlabeled)
    assert "def g()" in files2["solution.py"] and "def test_g" in files2["test_solution.py"]
    assert extract_python_files_from_response("no code here") == {}

    assert review_has_critical_issues("VERDICT: CRITICAL\n- off by one")
    assert not review_has_critical_issues("VERDICT: OK\nNo critical issues.")
    # No keyword-search fallback: without an explicit verdict line the state is "unknown".
    assert not review_has_critical_issues("Critical: division by zero unhandled")
    assert parse_review_verdict("Critical: division by zero unhandled") == "unknown"
    assert parse_review_verdict("No critical issues found; minor style nits.") == "unknown"


def test_trio_happy_path(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    spec_peer, coder_peer = _prime(
        app,
        transport,
        ["spec: add(a, b) returns sum", "VERDICT: OK\nLooks fine."],
        lambda rel: [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", _TEST),
            "Done.",
        ],
    )
    result = app.run_trio("Napiš funkci add")
    assert result.passed
    assert result.pytest_fix_iterations == 0
    assert not result.review_critical and not result.review_fix_applied
    for p in (result.spec_path, result.solution_path, result.test_path, result.review_path):
        assert p.is_file()
    assert "sum" in result.spec_path.read_text(encoding="utf-8")
    assert "/clear" in spec_peer.sent_lines and "/clear" in coder_peer.sent_lines
    assert all(len(line.encode("utf-8")) <= TRIO_PROMPT_BYTES + 150 for line in spec_peer.sent_lines + coder_peer.sent_lines)
    out = buf.getvalue()
    assert "pytest prošel" in out and "review.md" in out and "solution.py" in out


def test_trio_pytest_fail_fix_then_pass(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    spec_peer, coder_peer = _prime(
        app,
        transport,
        ["spec", "VERDICT: OK"],
        lambda rel: [
            _write_call(rel, "solution.py", _SOL_BAD),
            _write_call(rel, "test_solution.py", _TEST),
            "Initial version done.",
            # fix iteration 1: answer in a fenced block only (fallback extraction path)
            f"Fixed:\n### solution.py\n```python\n{_SOL_OK}```\n",
        ],
    )
    result = app.run_trio("add")
    assert result.passed
    assert result.pytest_fix_iterations == 1
    assert "return a + b" in result.solution_path.read_text(encoding="utf-8")
    assert any("pytest FAILED" in line for line in coder_peer.sent_lines)


def test_trio_critical_review_triggers_single_fix(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    sol_v2 = "def add(a, b):\n    return b + a\n"
    spec_peer, coder_peer = _prime(
        app,
        transport,
        ["spec", "VERDICT: CRITICAL\n- add ignores types"],
        lambda rel: [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", _TEST),
            "Done.",
            _write_call(rel, "solution.py", sol_v2),
            "Fixed per review.",
        ],
    )
    result = app.run_trio("add")
    assert result.review_critical and result.review_fix_applied
    assert result.passed
    assert "b + a" in result.solution_path.read_text(encoding="utf-8")
    assert any("Reviewer found critical" in line for line in coder_peer.sent_lines)
    assert "oprava prošla testy, ale nebyla znovu zkontrolována" in buf.getvalue()


def test_trio_cli_flag_runs_pipeline_and_exit_code(tmp_path: Path, monkeypatch) -> None:
    class PrimedApp(cli_main.AiosReplApp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.console = Console(file=StringIO(), no_color=True, width=120)
            _prime(
                self,
                self.transport,
                ["spec", "VERDICT: OK"],
                lambda rel: [
                    _write_call(rel, "solution.py", _SOL_OK),
                    _write_call(rel, "test_solution.py", _TEST),
                    "Done.",
                ],
            )

    monkeypatch.setattr(cli_main, "AiosReplApp", PrimedApp)
    args = cli_main.build_parser().parse_args(["--mock", "--trio", "add", "--cwd", str(tmp_path)])
    assert args.trio == "add"
    rc = cli_main.main(["--mock", "--trio", "add", "--cwd", str(tmp_path)])
    assert rc == 0
    rel = _run_rel(tmp_path)
    assert (tmp_path / rel / "solution.py").is_file()
    assert (tmp_path / rel / "review.md").is_file()


def test_trio_local_command_registered_and_usage(tmp_path: Path) -> None:
    from aios_cli.app import LOCAL_COMMANDS

    assert "/trio" in LOCAL_COMMANDS
    app, transport, buf = _make_test_app(tmp_path)
    assert app.handle_input("/trio") is True
    assert "Použití: /trio" in buf.getvalue()


# ---------------------------------------------------------------------------
# Wave 2.2: 16 KiB prompt budgets
# ---------------------------------------------------------------------------


def test_trio_and_peer_budgets_derive_from_serial_max_bytes() -> None:
    from aios_cli.tools import PEER_PROMPT_BYTES, ToolExecutor
    from aios_cli.transport import SERIAL_MAX_BYTES
    from aios_cli.trio import SERIAL_LINE_BYTES

    assert SERIAL_LINE_BYTES == SERIAL_MAX_BYTES
    assert 8000 < TRIO_PROMPT_BYTES < SERIAL_MAX_BYTES
    assert 8000 < PEER_PROMPT_BYTES < SERIAL_MAX_BYTES
    assert ToolExecutor().max_peer_prompt_bytes == PEER_PROMPT_BYTES


def test_trio_review_prompt_contains_full_files_and_fits_budget(tmp_path: Path) -> None:
    app, transport, _ = _make_test_app(tmp_path)
    spec_peer, _coder = _prime(app, transport, ["spec", "VERDICT: OK"], lambda rel: [])
    big_sol = "def f():\n    return 'č'\n" + "# pad\n" * 600  # ~3.6 KiB, over the old 850 B limit
    big_tst = "from solution import f\n\n\ndef test_f():\n    assert f() == 'č'\n" + "# pad\n" * 600
    from aios_cli.trio import TrioPipeline, TrioRunResult

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    result = TrioRunResult(
        task="t",
        run_dir=run_dir,
        spec_path=run_dir / "spec.md",
        solution_path=run_dir / "solution.py",
        test_path=run_dir / "test_solution.py",
        review_path=run_dir / "review.md",
        passed=True,
        pytest_output="1 passed in 0.01s",
    )
    result.solution_path.write_text(big_sol, encoding="utf-8")
    result.test_path.write_text(big_tst, encoding="utf-8")
    TrioPipeline(app)._review(result)
    prompt = spec_peer.sent_lines[-1]
    assert big_sol.replace("\n", " ").strip() in prompt
    assert big_tst.replace("\n", " ").strip() in prompt
    assert len(prompt.encode("utf-8")) <= TRIO_PROMPT_BYTES

    # Oversized files are truncated so the prompt still fits the budget.
    result.solution_path.write_text("x = 1\n" * 4000, encoding="utf-8")
    result.test_path.write_text("y = 2\n" * 4000, encoding="utf-8")
    TrioPipeline(app)._review(result)
    assert len(spec_peer.sent_lines[-1].encode("utf-8")) <= TRIO_PROMPT_BYTES


# ---------------------------------------------------------------------------
# Trust fixes: verdict parser, fallback extraction, empty replies, review-fix verification
# ---------------------------------------------------------------------------


def test_trio_verdict_parser_states() -> None:
    assert parse_review_verdict("**VERDICT:** OK\nCritical issues: none.") == "ok"
    assert parse_review_verdict("Verdikt: OK\nKritické chyby: žádné") == "ok"
    assert parse_review_verdict("VERDICT: **OK**") == "ok"
    assert parse_review_verdict("`verdict = critical`") == "critical"
    assert parse_review_verdict("VERDIKT - CRITICAL") == "critical"
    # Several verdict lines: the last one wins, in both directions.
    assert parse_review_verdict("VERDICT: OK\nOn closer look the loop is wrong.\nVERDICT: CRITICAL") == "critical"
    assert parse_review_verdict("VERDICT: CRITICAL\nActually fine.\nVERDICT: OK") == "ok"
    assert parse_review_verdict("Looks fine. Critical issues: none.") == "unknown"
    assert parse_review_verdict("") == "unknown"
    assert not review_has_critical_issues("**VERDICT:** OK\nCritical issues: none.")


def test_trio_fallback_extraction_rules() -> None:
    from aios_cli.trio import _extract_blocks, _fallback_may_write

    # Fence info string and first-line comment count as labels.
    assert _extract_blocks("```python solution.py\ndef f(): return 1\n```")["solution.py"][1] is True
    assert _extract_blocks("```python\n# test_solution.py\ndef test_f(): pass\n```")["test_solution.py"][1] is True
    assert _extract_blocks("```python\nprint(1)\n```")["solution.py"][1] is False

    # One block holding both files, separated by path-prefixed filename comments (VM 253, 2026-12-01).
    both = _extract_blocks(
        "```python\n# scratch/run_x/solution.py\n\nclass Game:\n    pass\n\n"
        "# scratch/run_x/test_solution.py\n\nfrom solution import Game\n\ndef test_g():\n    Game()\n```"
    )
    assert set(both) == {"solution.py", "test_solution.py"}
    assert both["solution.py"][1] is True and "def test_g" not in both["solution.py"][0]
    assert both["test_solution.py"][1] is True and "class Game" not in both["test_solution.py"][0]
    # An indented filename comment is not a file boundary.
    one = _extract_blocks("```python\ndef f():\n    # solution.py\n    return 1\n```")
    assert set(one) == {"solution.py"} and "return 1" in one["solution.py"][0]

    existing = "def add(a, b):\n    return a + b\n\n\nclass K:\n    pass\n"
    assert _fallback_may_write(None, "print(1)\n", False)  # new file
    assert not _fallback_may_write(None, "def broken(:\n", True)  # never unparsable
    assert not _fallback_may_write(existing, "print(add(1, 2))\n", False)
    assert not _fallback_may_write(existing, "def add(a, b):\n    return 0\n", False)  # misses K
    assert _fallback_may_write(existing, existing + "def extra(): pass\n", False)
    assert _fallback_may_write(existing, "print('x')\n", True)  # labelled


def _fix_pass_app(tmp_path: Path, fix_answer):
    app, transport, buf = _make_test_app(tmp_path)
    _prime(
        app,
        transport,
        ["spec", "VERDICT: OK"],
        lambda rel: [
            _write_call(rel, "solution.py", _SOL_BAD),
            _write_call(rel, "test_solution.py", _TEST),
            "Initial.",
            fix_answer(rel),
            "Still nothing.",
        ],
    )
    return app, buf


def test_trio_fix_pass_snippet_does_not_clobber_files(tmp_path: Path) -> None:
    app, _ = _fix_pass_app(tmp_path, lambda rel: "Change it like this: ```python\nprint(add(1,2))\n```")
    result = app.run_trio("add")
    assert not result.passed
    assert result.solution_path.read_text(encoding="utf-8") == _SOL_BAD
    assert result.test_path.read_text(encoding="utf-8") == _TEST


def test_trio_fix_pass_unparseable_block_not_written(tmp_path: Path) -> None:
    app, _ = _fix_pass_app(
        tmp_path, lambda rel: "### solution.py\n```python\ndef add(a, b:\n    return a + b\n```"
    )
    result = app.run_trio("add")
    assert result.solution_path.read_text(encoding="utf-8") == _SOL_BAD


def test_trio_fix_pass_test_file_protected_unless_labelled(tmp_path: Path) -> None:
    weak_test = "from solution import add\n\n\ndef test_add():\n    assert True\n"
    app, _ = _fix_pass_app(tmp_path, lambda rel: f"```python\n{weak_test}```")
    result = app.run_trio("add")
    assert result.test_path.read_text(encoding="utf-8") == _TEST  # unlabelled test block ignored


def test_trio_fix_pass_labelled_block_replaces(tmp_path: Path) -> None:
    app, _ = _fix_pass_app(tmp_path, lambda rel: f"### solution.py\n```python\n{_SOL_OK}```")
    result = app.run_trio("add")
    assert result.passed and result.pytest_fix_iterations == 1
    assert result.solution_path.read_text(encoding="utf-8") == _SOL_OK


def test_trio_empty_spec_twice_aborts(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    _spec, coder_peer = _prime(app, transport, ["", "   "], lambda rel: [])
    result = app.run_trio("add")
    assert not result.passed
    assert result.errors and "prázdný spec" in result.errors[0]
    assert not result.solution_path.exists()
    assert not any("Task:" in line for line in coder_peer.sent_lines)
    assert "Trio selhalo" in buf.getvalue()


def test_trio_empty_spec_retry_succeeds(tmp_path: Path) -> None:
    app, transport, _ = _make_test_app(tmp_path)
    _prime(
        app,
        transport,
        ["", "spec after retry", "VERDICT: OK"],
        lambda rel: [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", _TEST),
            "Done.",
        ],
    )
    result = app.run_trio("add")
    assert result.passed
    assert "spec after retry" in result.spec_path.read_text(encoding="utf-8")


def test_trio_empty_review_twice_means_not_performed(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    _spec, coder_peer = _prime(
        app,
        transport,
        ["spec", "", ""],
        lambda rel: [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", _TEST),
            "Done.",
        ],
    )
    result = app.run_trio("add")
    assert result.passed  # exit code still follows pytest
    assert result.review_verdict == "not_performed"
    assert not result.review_critical and not result.review_fix_applied
    assert "neproběhlo" in result.review_path.read_text(encoding="utf-8")
    out = buf.getvalue()
    assert "review neproběhlo" in out and "bez kritických chyb" not in out
    assert not any("Reviewer found critical" in line for line in coder_peer.sent_lines)


def test_trio_unknown_verdict_triggers_no_fix_and_prompt_asks_verdict_last(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    spec_peer, coder_peer = _prime(
        app,
        transport,
        ["spec", "Critical issues: none, looks fine."],
        lambda rel: [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", _TEST),
            "Done.",
        ],
    )
    result = app.run_trio("add")
    assert result.review_verdict == "unknown" and not result.review_fix_applied
    assert "verdikt nerozpoznán" in buf.getvalue()
    assert not any("Reviewer found critical" in line for line in coder_peer.sent_lines)
    assert result.review_followup_asked  # one follow-up; the mock echo names both words -> still unknown
    assert "exactly one word" in spec_peer.sent_lines[-1]
    assert "## Follow-up" in result.review_path.read_text(encoding="utf-8")
    prompt = spec_peer.sent_lines[-2]
    assert "LAST line" in prompt and "the word VERDICT, a colon" in prompt
    assert "VERDICT: OK" not in prompt and "VERDICT: CRITICAL" not in prompt  # nothing echoable as a verdict


def test_trio_review_fix_breaking_tests_is_restored(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    _prime(
        app,
        transport,
        ["spec", "The code is wrong.\nVERDICT: CRITICAL"],
        lambda rel: [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", _TEST),
            "Done.",
            _write_call(rel, "solution.py", _SOL_BAD),
            "Fixed (not really).",
        ],
    )
    result = app.run_trio("add")
    assert result.review_critical and result.review_fix_applied and not result.review_fix_kept
    assert result.solution_path.read_text(encoding="utf-8") == _SOL_OK  # snapshot restored
    assert result.passed  # re-run on restored files
    out = buf.getvalue()
    assert "oprava zahozena" in out and "zůstávají otevřené" in out
    assert "opraveno" not in out


# -- review follow-up: extraction labels, verdict echoes, fix-pass integrity -----------------
_TEST2 = (
    "from solution import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n\n\n"
    "def test_add_zero():\n    assert add(0, 0) == 0\n"
)
_TEST3 = _TEST2 + "\n\ndef test_add_neg():\n    assert add(-1, -1) == -2\n"
_TEST1 = "from solution import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def _trio_run(tmp_path: Path, spec_answers, coder_fn, task: str = "add"):
    app, transport, buf = _make_test_app(tmp_path)
    _prime(app, transport, spec_answers, coder_fn)
    return app.run_trio(task), buf


def _base(rel: str, test: str = _TEST2, sol: str = _SOL_BAD) -> list[str]:
    return [_write_call(rel, "solution.py", sol), _write_call(rel, "test_solution.py", test), "Initial."]


def test_trio_prose_mention_is_a_hint_not_a_label() -> None:
    from aios_cli.trio import _extract_blocks

    prose = "I did not touch test_solution.py; here is the fixed code:\n```python\ndef f(): return 1\n```"
    blocks = _extract_blocks(prose)
    assert set(blocks) == {"solution.py"} and blocks["solution.py"][1] is False

    hint = "Here are the tests for test_solution.py:\n```python\ndef test_f():\n    pass\n```"
    blocks = _extract_blocks(hint)
    assert set(blocks) == {"test_solution.py"} and blocks["test_solution.py"][1] is False

    hint_sol = "Updated solution.py:\n```python\ndef f(): return 2\n```"
    assert _extract_blocks(hint_sol)["solution.py"] == ("def f(): return 2\n", False)


def test_trio_prose_mention_does_not_overwrite_test_file_in_fix_pass(tmp_path: Path) -> None:
    fix = "I did not touch test_solution.py; here is the fixed code:\n```python\n" + _SOL_OK + "```"
    result, _ = _trio_run(
        tmp_path, ["spec", "VERDICT: OK"], lambda rel: _base(rel, _TEST1) + [fix, "Done."]
    )
    assert result.test_path.read_text(encoding="utf-8") == _TEST1
    assert result.passed and result.solution_path.read_text(encoding="utf-8") == _SOL_OK


def test_trio_bare_filename_fence_is_a_label() -> None:
    from aios_cli.trio import _extract_blocks

    blocks = _extract_blocks("```solution.py\ndef f(): return 1\n```\n```test_solution.py\ndef test_f(): pass\n```")
    assert blocks["solution.py"][1] is True and blocks["test_solution.py"][1] is True
    assert _extract_blocks("```python test_solution.py\ndef test_f(): pass\n```")["test_solution.py"][1]
    assert _extract_blocks("```python\n  # solution.py \ndef f(): pass\n```")["solution.py"][1]
    # A comment that merely mentions the file is not a label.
    assert _extract_blocks("```python\n# see solution.py\ndef test_f(): pass\n```")["test_solution.py"][1] is False


def test_trio_test_blocks_never_target_solution_and_vice_versa() -> None:
    from aios_cli.trio import _extract_blocks

    assert _extract_blocks("```python solution.py\ndef test_f():\n    pass\n```") == {}
    assert _extract_blocks("```solution.py\nimport os\ndef test_f():\n    pass\n```") == {}
    assert _extract_blocks("```python test_solution.py\ndef f(): return 1\n```") == {}
    # A prose hint contradicting the content is ignored.
    assert set(_extract_blocks("solution.py:\n```python\ndef test_f(): pass\n```")) == {"test_solution.py"}


def test_trio_unparseable_labelled_block_does_not_shadow_valid_unlabelled() -> None:
    from aios_cli.trio import _extract_blocks

    text = "```python\ndef f(): return 1\n```\n```python solution.py\ndef f(:\n```"
    assert _extract_blocks(text)["solution.py"][0] == "def f(): return 1\n"
    # A valid labelled block still beats an unlabelled one.
    text2 = "```python\ndef f(): return 1\n```\n```python solution.py\ndef f(): return 2\n```"
    assert _extract_blocks(text2)["solution.py"] == ("def f(): return 2\n", True)


def test_trio_verdict_echo_of_prompt_template_is_unknown() -> None:
    assert parse_review_verdict("VERDICT: OK or VERDICT: CRITICAL") == "unknown"
    assert parse_review_verdict("VERDICT: OK/CRITICAL") == "unknown"
    assert parse_review_verdict("verdict: critical / ok") == "unknown"
    # An echo after the real verdict is skipped; an echo as the only candidate is unknown.
    assert parse_review_verdict("VERDICT: CRITICAL\nEnd with VERDICT: OK or VERDICT: CRITICAL") == "critical"
    assert parse_review_verdict("VERDICT: OK/CRITICAL\nVERDICT: OK") == "ok"
    assert parse_review_verdict("1. VERDICT: CRITICAL") == "critical"
    assert parse_review_verdict("Summary\n* VERDICT: OK") == "ok"
    assert parse_review_verdict("2) Verdikt: ok") == "ok"
    # "ok" inside another word is not the second option.
    assert parse_review_verdict("VERDICT: CRITICAL (token handling)") == "critical"


def test_trio_fix_pass_removes_foreign_files(tmp_path: Path) -> None:
    result, buf = _trio_run(
        tmp_path,
        ["spec", "VERDICT: OK"],
        lambda rel: _base(rel, _TEST1)
        + [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "conftest.py", "collect_ignore_glob = ['*']\n"),
            "Done.",
        ],
    )
    assert result.passed
    assert not (result.run_dir / "conftest.py").exists()
    assert "conftest.py" in buf.getvalue() and "Odstraněno" in buf.getvalue()
    left = {p.name for p in result.run_dir.iterdir()} - {"__pycache__", ".pytest_cache"}
    assert left <= {"spec.md", "solution.py", "test_solution.py", "review.md"}


def test_trio_initial_pass_removes_foreign_files_and_dirs(tmp_path: Path) -> None:
    result, _ = _trio_run(
        tmp_path,
        ["spec", "VERDICT: OK"],
        lambda rel: [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", _TEST1),
            _write_call(rel, "sub/helper.py", "x = 1\n"),
            "Done.",
        ],
    )
    assert result.passed and not (result.run_dir / "sub").exists()


def test_trio_fix_pass_dropping_a_test_restores_test_file(tmp_path: Path) -> None:
    result, buf = _trio_run(
        tmp_path,
        ["spec", "VERDICT: OK"],
        lambda rel: _base(rel, _TEST2)
        + [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", _TEST1),  # drops test_add_zero
            "Done.",
        ],
    )
    assert result.test_path.read_text(encoding="utf-8") == _TEST2
    assert not result.tests_modified and "byly během opravy upraveny" not in buf.getvalue()
    assert result.passed


def test_trio_fix_pass_adding_a_test_is_kept_and_reported(tmp_path: Path) -> None:
    result, buf = _trio_run(
        tmp_path,
        ["spec", "VERDICT: OK"],
        lambda rel: _base(rel, _TEST2)
        + [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", _TEST3),
            "Done.",
        ],
    )
    assert result.passed and result.tests_modified
    assert "test_add_neg" in result.test_path.read_text(encoding="utf-8")
    assert "testy byly během opravy upraveny" in buf.getvalue()


def test_trio_fix_pass_unparseable_test_rewrite_is_reverted(tmp_path: Path) -> None:
    result, _ = _trio_run(
        tmp_path,
        ["spec", "VERDICT: OK"],
        lambda rel: _base(rel, _TEST2)
        + [
            _write_call(rel, "solution.py", _SOL_OK),
            _write_call(rel, "test_solution.py", "def test_add(:\n"),
            "Done.",
        ],
    )
    assert result.test_path.read_text(encoding="utf-8") == _TEST2 and result.passed


def test_trio_hostile_nested_blocks_do_not_crash() -> None:
    from aios_cli.trio import _extract_blocks, _top_level_names

    for evil in ("(" * 200000, "[" * 200000, "1" + "+1" * 200000, "-" * 200000 + "1", "\x00"):
        assert _top_level_names(evil) is None
        _extract_blocks(f"```python solution.py\n{evil}\n```\n```python\n{evil}\n```")


def test_trio_hostile_nested_fix_block_does_not_crash_pipeline(tmp_path: Path) -> None:
    evil = "x = " + "(" * 100000 + "1" + ")" * 100000
    block = f"```python solution.py\n{evil}\n```"
    result, _ = _trio_run(
        tmp_path, ["spec", "VERDICT: OK"], lambda rel: _base(rel, _TEST1) + [block, block]
    )
    assert result.solution_path.read_text(encoding="utf-8") == _SOL_BAD


def test_trio_discard_wording_when_fix_broke_passing_tests(tmp_path: Path) -> None:
    result, buf = _trio_run(
        tmp_path,
        ["spec", "VERDICT: CRITICAL"],
        lambda rel: _base(rel, _TEST1, _SOL_OK)
        + [
            _write_call(rel, "solution.py", _SOL_BAD),
            _write_call(rel, "conftest.py", "x = 1\n"),
            "Done.",
        ],
    )
    out = buf.getvalue()
    assert result.review_fix_baseline_passed and not result.review_fix_kept
    assert "oprava zahozena (rozbila testy)" in out and "nepomohla" not in out
    assert result.solution_path.read_text(encoding="utf-8") == _SOL_OK
    assert not (result.run_dir / "conftest.py").exists()  # run dir back to the snapshot
    assert result.passed


def test_trio_discard_wording_when_tests_were_already_failing(tmp_path: Path) -> None:
    result, buf = _trio_run(
        tmp_path,
        ["spec", "VERDICT: CRITICAL"],
        lambda rel: _base(rel, _TEST1, _SOL_BAD) + ["No idea.", "No idea.", "Still no idea.", "Nope."],
    )
    out = buf.getvalue()
    assert not result.passed and result.review_fix_applied and not result.review_fix_baseline_passed
    assert "oprava zahozena (nepomohla" in out and "rozbila testy" not in out
    assert "zůstávají otevřené" in out


def test_trio_empty_review_once_then_valid_review_is_used(tmp_path: Path) -> None:
    result, buf = _trio_run(
        tmp_path,
        ["spec", "", "Fine.\nVERDICT: OK"],
        lambda rel: _base(rel, _TEST1, _SOL_OK),
    )
    assert result.review_verdict == "ok" and result.passed
    assert "zkouším znovu" in buf.getvalue()
    assert "VERDICT: OK" in result.review_path.read_text(encoding="utf-8")


# -- verdict follow-up, lenient "OK, no critical ..." lines, more test functions ---------------
def test_trio_verdict_line_mentioning_the_other_word_counts_by_first_word() -> None:
    assert parse_review_verdict("VERDICT: OK, no critical issues") == "ok"
    assert parse_review_verdict("VERDICT: OK - nothing critical found") == "ok"
    assert parse_review_verdict("VERDICT: CRITICAL, definitely not OK") == "critical"
    assert parse_review_verdict("VERDICT: not OK, critical") == "unknown"
    # Side-by-side alternatives stay an echo.
    assert parse_review_verdict("VERDICT: OK, CRITICAL") == "unknown"
    assert parse_review_verdict("VERDICT: OK | CRITICAL") == "unknown"
    assert parse_review_verdict("Verdikt: OK nebo CRITICAL") == "unknown"


def test_trio_followup_verdict_parser() -> None:
    from aios_cli.trio import parse_followup_verdict

    assert parse_followup_verdict("OK") == "ok"
    assert parse_followup_verdict("**Critical.**") == "critical"
    assert parse_followup_verdict("I cannot name one.\nVERDICT: OK") == "ok"
    assert parse_followup_verdict("OK or CRITICAL") == "unknown"
    assert parse_followup_verdict("The verdict is OK") == "unknown"  # not a bare word, no verdict line
    assert parse_followup_verdict("") == "unknown"


def test_trio_unknown_verdict_resolved_by_followup(tmp_path: Path) -> None:
    result, buf = _trio_run(
        tmp_path,
        ["spec", "Looks fine to me.", "OK"],
        lambda rel: _base(rel, _TEST1, _SOL_OK),
    )
    assert result.review_first_verdict == "unknown" and result.review_verdict == "ok"
    assert result.review_followup_asked and not result.review_fix_applied
    assert "verdikt až po doplňujícím dotazu" in buf.getvalue()
    text = result.review_path.read_text(encoding="utf-8")
    assert "Looks fine to me." in text and "## Follow-up" in text


def test_trio_unknown_verdict_followup_critical_triggers_fix(tmp_path: Path) -> None:
    sol_v2 = "def add(a, b):\n    return b + a\n"
    result, buf = _trio_run(
        tmp_path,
        ["spec", "Hmm.", "CRITICAL"],
        lambda rel: _base(rel, _TEST1, _SOL_OK) + [_write_call(rel, "solution.py", sol_v2), "Fixed."],
    )
    assert result.review_first_verdict == "unknown" and result.review_critical
    assert result.review_fix_applied and result.review_fix_kept


def test_trio_critical_with_passing_tests_withdrawn_on_followup(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    spec_peer, coder_peer = _prime(
        app,
        transport,
        ["spec", "VERDICT: CRITICAL", "I cannot name a failing input; the code is correct.\nVERDICT: OK"],
        lambda rel: _base(rel, _TEST1, _SOL_OK),
    )
    result = app.run_trio("add")
    assert result.review_first_verdict == "critical" and result.review_verdict == "ok"
    assert not result.review_critical and not result.review_fix_applied and result.passed
    assert "concrete input" in spec_peer.sent_lines[-1]
    assert not any("Reviewer found critical" in line for line in coder_peer.sent_lines)
    assert "vzal CRITICAL po doplňujícím dotazu zpět" in buf.getvalue()


def test_trio_critical_confirmed_on_followup_passes_counterexample_to_coder(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    sol_v2 = "def add(a, b):\n    return b + a\n"
    _spec, coder_peer = _prime(
        app,
        transport,
        ["spec", "VERDICT: CRITICAL", "add('a', 1) raises TypeError.\nVERDICT: CRITICAL"],
        lambda rel: _base(rel, _TEST1, _SOL_OK) + [_write_call(rel, "solution.py", sol_v2), "Fixed."],
    )
    result = app.run_trio("add")
    assert result.review_critical and result.review_fix_applied and result.review_followup_asked
    fix_prompt = next(line for line in coder_peer.sent_lines if "Reviewer found critical" in line)
    assert "raises TypeError" in fix_prompt


def test_trio_critical_with_failing_tests_gets_no_followup(tmp_path: Path) -> None:
    app, transport, buf = _make_test_app(tmp_path)
    spec_peer, _coder = _prime(
        app,
        transport,
        ["spec", "VERDICT: CRITICAL"],
        lambda rel: _base(rel, _TEST1, _SOL_BAD) + ["No idea.", "No idea.", "Still no idea.", "Nope."],
    )
    result = app.run_trio("add")
    assert result.review_critical and not result.review_followup_asked
    assert not any("concrete input" in line for line in spec_peer.sent_lines)


def test_trio_coder_prompt_asks_for_several_test_functions(tmp_path: Path) -> None:
    from aios_cli.trio import MIN_TEST_FUNCTIONS

    app, transport, buf = _make_test_app(tmp_path)
    _spec, coder_peer = _prime(app, transport, ["spec", "VERDICT: OK"], lambda rel: _base(rel, _TEST1, _SOL_OK))
    app.run_trio("add")
    code_prompt = next(line for line in coder_peer.sent_lines if "write_file" in line)
    assert f"at least {MIN_TEST_FUNCTIONS} separate test_ functions" in code_prompt
