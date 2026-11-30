"""Tool-output budget: per-VM limit, head+tail truncation, pytest summary, prefill allowance."""

from __future__ import annotations

from pathlib import Path

from aios_cli.__main__ import build_parser
from aios_cli.app import AiosReplApp
from aios_cli.tools import (
    TOOL_RESULT_BYTES_MAX,
    TOOL_RESULT_BYTES_MIN,
    ToolCall,
    ToolExecutor,
    ToolResult,
    format_tool_result_for_model,
    summarize_pytest_output,
    truncate_head_tail,
)
from aios_cli.transport import MockTransport


def _app(tmp_path: Path, vmid: int = 250, **kwargs) -> AiosReplApp:
    return AiosReplApp(
        transport=MockTransport(vmid=vmid),
        cwd=tmp_path,
        history_path=tmp_path / "history",
        no_color=True,
        **kwargs,
    )


def test_truncate_head_tail_keeps_both_ends_within_budget() -> None:
    text = "HEAD-" + "ž🚀x" * 400 + "-TAIL"
    out, cut = truncate_head_tail(text, 200)
    assert cut is True
    assert out.startswith("HEAD-") and out.endswith("-TAIL")
    assert len(out.encode("utf-8")) <= 200
    dropped = int(out.split("[truncated ")[1].split(" B]")[0])
    kept = len(out.encode("utf-8")) - len(f" ...[truncated {dropped} B]... ".encode("utf-8"))
    assert kept + dropped == len(text.encode("utf-8"))

    assert truncate_head_tail("short", 200) == ("short", False)
    assert truncate_head_tail("anything", 0) == ("", True)
    # Too small for a marker plus a useful tail: plain head cut, still within budget.
    tiny, cut = truncate_head_tail("a" * 500, 40)
    assert cut is True and len(tiny.encode("utf-8")) <= 40


def test_format_tool_result_keeps_prefix_tail_and_close_tag() -> None:
    res = ToolResult(name="read_file", ok=True, output="first\n" + "x\n" * 800 + "last line")
    line = format_tool_result_for_model(res, max_bytes=300)
    assert line.startswith("<tool_response>[read_file ok] first | ")
    assert line.endswith("last line</tool_response>")
    assert "[truncated " in line
    assert len(line.encode("utf-8")) <= 300


def test_read_file_result_shows_file_end(tmp_path: Path) -> None:
    (tmp_path / "log.txt").write_text("start\n" + "middle\n" * 500 + "THE END\n", encoding="utf-8")
    res = ToolExecutor(cwd=tmp_path, max_result_bytes=300).execute(
        ToolCall(name="read_file", arguments={"path": "log.txt"})
    )
    assert res.truncated is True
    assert res.output.startswith("[file=log.txt ")
    assert res.output.rstrip().endswith("THE END")
    assert len(res.output.encode("utf-8")) <= 300


def test_run_pytest_output_is_first_failure_plus_summary(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "test_many.py").write_text(
        "def test_ok():\n    assert True\n\n"
        "def test_alpha():\n    data = list(range(200))\n    assert data == [], 'alpha broke'\n\n"
        "def test_beta():\n    assert 1 == 2, 'beta broke'\n",
        encoding="utf-8",
    )
    ex = ToolExecutor(cwd=tmp_path, max_result_bytes=600, pytest_timeout=60)
    res = ex.execute(ToolCall(name="run_pytest", arguments={}))
    assert res.ok is False
    assert res.truncated is True
    lines = res.output.splitlines()
    assert "test_alpha" in lines[0]
    assert lines[-1].startswith("2 failed, 1 passed in ")
    assert "[+1 more not shown]" in res.output
    assert "test_beta" not in res.output
    assert len(res.output.encode("utf-8")) <= 600

    (scratch / "test_many.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    ok = ex.execute(ToolCall(name="run_pytest", arguments={}))
    assert ok.ok is True and ok.truncated is False
    assert ok.output.startswith("1 passed in ")
    assert "\n" not in ok.output


def test_summarize_pytest_output_edge_cases() -> None:
    # Classic (non -q) decorated summary line.
    text = "collected 1 item\n\ntest_a.py .\n\n===== 1 passed, 1 warning in 0.01s ====="
    assert summarize_pytest_output(text, 500) == ("1 passed, 1 warning in 0.01s", False)

    # Collection error.
    text = (
        "==== ERRORS ====\n"
        "____ ERROR collecting test_x.py ____\n"
        "ImportError: no module named foo\n"
        "=== short test summary info ===\n"
        "ERROR test_x.py\n"
        "!!!! Interrupted: 1 error during collection !!!!\n"
        "1 error in 0.10s"
    )
    out, cut = summarize_pytest_output(text, 500)
    assert out == "____ ERROR collecting test_x.py ____\nImportError: no module named foo\n1 error in 0.10s"
    assert cut is False

    # No summary line (crash): head+tail only.
    crash = "Traceback\n" + "frame\n" * 300 + "SystemError: boom"
    out, cut = summarize_pytest_output(crash, 200)
    assert cut is True and out.startswith("Traceback") and out.endswith("SystemError: boom")

    # A long single failure keeps the summary line last and stays within budget.
    long_fail = "____ test_big ____\n" + "E   detail line\n" * 400 + "1 failed in 1.00s"
    out, cut = summarize_pytest_output(long_fail, 300)
    assert cut is True and out.endswith("\n1 failed in 1.00s")
    assert out.startswith("____ test_big ____")
    assert len(out.encode("utf-8")) <= 300


def test_tool_budget_follows_vm_and_user_override(tmp_path: Path) -> None:
    app = _app(tmp_path, vmid=250)
    assert app.tool_executor.max_result_bytes == 760
    app.switch_vm(252, quiet=True)
    assert app.tool_executor.max_result_bytes == 2048
    assert app.tool_executor.model_line_bytes == 2048 + 140

    app.handle_input("/tools bytes 4000")
    assert app.tool_executor.max_result_bytes == 4000
    app.switch_vm(250, quiet=True)
    assert app.tool_executor.max_result_bytes == 4000  # override survives a VM switch
    app.handle_input("/tools bytes 999999")
    assert app.tool_executor.max_result_bytes == TOOL_RESULT_BYTES_MAX
    app.handle_input("/tools bytes nonsense")
    assert app.tool_executor.max_result_bytes == TOOL_RESULT_BYTES_MAX
    app.handle_input("/tools bytes auto")
    assert app.tool_executor.max_result_bytes == 760

    flagged = _app(tmp_path, vmid=252, tool_result_bytes=10)
    assert flagged.tool_executor.max_result_bytes == TOOL_RESULT_BYTES_MIN
    assert build_parser().parse_args(["--tool-bytes", "1500"]).tool_bytes == 1500
    assert build_parser().parse_args([]).tool_bytes is None


def test_tool_line_sent_to_model_uses_active_budget(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("A" * 5000 + "Z-END", encoding="utf-8")
    app = _app(tmp_path, vmid=252)
    res = app.tool_executor.execute(ToolCall(name="read_file", arguments={"path": "big.txt"}))
    line = app._tool_line(res)
    assert 1500 < len(line.encode("utf-8")) <= 2048 + 140
    assert line.endswith("Z-END</tool_response>")


def test_relay_prefill_allowance_tolerates_silence_after_send() -> None:
    import base64
    import socket
    import subprocess
    import sys
    import threading
    import time

    from aios_cli.transport import _build_remote_relay_script

    def run(allowance: float) -> subprocess.CompletedProcess:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)

        def serve() -> None:
            conn, _ = srv.accept()
            received = bytearray()
            try:
                while not received.endswith(b"\r\n"):
                    data = conn.recv(64)
                    if not data:
                        return
                    received.extend(data)
                    conn.sendall(data)
                time.sleep(1.5)  # silent prefill
                conn.sendall(b"\nok answer\nasm-llm> ")
            except OSError:
                pass
            finally:
                conn.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        script = _build_remote_relay_script(
            252,
            base64.b64encode(b"hello").decode("ascii"),
            timeout=0.4,
            max_total_timeout=30.0,
            prefill_allowance=allowance,
        )
        script = script.replace("socket.AF_UNIX", "socket.AF_INET").replace(
            "sock.connect(sock_path)", f"sock.connect(('127.0.0.1', {port}))"
        )
        res = subprocess.run([sys.executable, "-u", "-"], input=script.encode("utf-8"), capture_output=True, timeout=60)
        t.join(timeout=5)
        srv.close()
        return res

    ok = run(5.0)
    assert ok.returncode == 0, ok.stderr.decode("utf-8", "replace")
    assert ok.stdout.endswith(b"ok answer\nasm-llm> ")

    stalled = run(0.0)
    assert stalled.returncode != 0
    assert b"idle" in stalled.stderr


def test_send_line_scales_prefill_allowance_with_line_length(monkeypatch) -> None:
    import aios_cli.transport as tr

    seen: list[float] = []

    def fake_build(vmid, payload_b64, timeout, max_total_timeout=1800.0, prefill_allowance=0.0):
        seen.append(prefill_allowance)
        raise RuntimeError("stop before ssh")

    monkeypatch.setattr(tr, "_build_remote_relay_script", fake_build)
    transport = tr.BareMetalSerialTransport()
    for line in ("x" * 1024, "x" * 2048):
        try:
            transport.send_line(line)
        except RuntimeError:
            pass
    assert seen == [tr.SERIAL_PREFILL_S_PER_KIB, 2 * tr.SERIAL_PREFILL_S_PER_KIB]
