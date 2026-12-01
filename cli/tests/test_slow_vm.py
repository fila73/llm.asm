"""VM 255 (Superman 235B) slow-VM handling: per-profile timeouts and mode switching."""

from __future__ import annotations

import subprocess
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from aios_cli.__main__ import build_parser
from aios_cli.app import AiosReplApp
from aios_cli.transport import (
    BareMetalSerialTransport,
    MockProxmoxController,
    MockTransport,
    ProxmoxController,
)
from aios_cli.vm_registry import get_vm_profile


def test_profile_timeouts_keep_old_defaults_and_raise_255() -> None:
    for vmid in (250, 252, 253, 254):
        p = get_vm_profile(vmid)
        assert p is not None
        assert (p.default_timeout, p.max_total_timeout, p.start_timeout, p.stop_timeout) == (
            120.0,
            1800.0,
            300,
            30,
        )
    p255 = get_vm_profile(255)
    assert p255 is not None
    assert p255.default_timeout == 600.0
    assert p255.max_total_timeout == 3600.0
    assert p255.start_timeout == 900


def test_transport_takes_timeouts_from_profile_and_restores_on_switch() -> None:
    t = BareMetalSerialTransport(vmid=252)
    assert (t.timeout, t.max_total_timeout) == (120.0, 1800.0)
    t255 = t.clone_for_vm(255)
    assert (t255.timeout, t255.max_total_timeout) == (600.0, 3600.0)
    back = t255.clone_for_vm(253)
    assert (back.timeout, back.max_total_timeout) == (120.0, 1800.0)
    # unregistered VM falls back to the old defaults
    assert BareMetalSerialTransport(vmid=999).timeout == 120.0


def test_explicit_timeout_wins_over_profile_on_every_switch() -> None:
    t = BareMetalSerialTransport(vmid=252, timeout=45.0)
    t255 = t.clone_for_vm(255)
    assert t255.timeout == 45.0
    assert t255.max_total_timeout == 3600.0
    assert t255.clone_for_vm(250).timeout == 45.0
    # total cap is never below the idle timeout
    assert BareMetalSerialTransport(vmid=252, timeout=5000.0).max_total_timeout == 5000.0


def test_cli_timeout_option_default_is_none_so_profile_applies() -> None:
    assert build_parser().parse_args([]).timeout is None
    assert build_parser().parse_args(["--vmid", "255"]).timeout is None
    assert build_parser().parse_args(["--timeout", "30"]).timeout == 30.0


def _capture_run(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], float | None]]:
    calls: list[tuple[list[str], float | None]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs.get("timeout")))  # type: ignore[arg-type]
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_start_vm_255_uses_900s_and_longer_ssh_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _capture_run(monkeypatch)
    ProxmoxController().start_vm(255)
    cmd, ssh_timeout = calls[0]
    assert cmd[-5:] == ["qm", "start", "255", "--timeout", "900"]
    assert ssh_timeout is not None and ssh_timeout > 900


def test_stop_vm_uses_profile_timeout_unless_given(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _capture_run(monkeypatch)
    ctrl = ProxmoxController()
    ctrl.stop_vm(255)
    ctrl.stop_vm(252)
    ctrl.stop_vm(252, 5)
    assert [c[0][-1] for c in calls] == ["120", "30", "5"]
    assert calls[0][1] is not None and calls[0][1] > 120


def test_mode_switch_stops_before_starting_and_never_touches_105_106(tmp_path: Path) -> None:
    vms = MockProxmoxController().vms
    for vid in (252, 253, 254):
        vms[vid]["status"] = "running"
    for vid in (105, 106):
        vms[vid] = {"vmid": vid, "name": f"other-{vid}", "status": "running", "mem_mb": 4096}
    prox = MockProxmoxController(vms=vms)
    app = AiosReplApp(
        transport=MockTransport(vmid=252, proxmox=prox),
        no_color=True,
        history_path=tmp_path / "h",
        proxmox=prox,
    )
    app.console = Console(file=StringIO(), force_terminal=False, no_color=True, width=140)

    assert app.switch_mode("superman") is True
    assert prox.actions == [("stop", 252), ("stop", 253), ("stop", 254), ("start", 255)]

    prox.actions.clear()
    assert app.switch_mode("trio") is True
    assert prox.actions[0] == ("stop", 255)
    assert prox.actions[1:] == [("start", 252), ("start", 253), ("start", 254)]
    assert vms[105]["status"] == "running" and vms[106]["status"] == "running"
    assert all(vid not in (105, 106) for _, vid in prox.actions)
