"""CLI entrypoint for `aios-cli`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .app import AiosReplApp, configure_utf8_console
from .transport import (
    BareMetalSerialTransport,
    MockProxmoxController,
    MockTransport,
    ProxmoxController,
)
from .vm_registry import SYSTEM_PROMPT_AUTO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aios-cli",
        description="Interactive terminal CLI for bare-metal LLM OS over Proxmox serial.",
    )
    parser.add_argument("--host", default="10.0.1.63", help="Proxmox host IP/hostname (default: 10.0.1.63)")
    parser.add_argument("--user", default="root", help="SSH username (default: root)")
    parser.add_argument("--vmid", type=int, default=250, help="Proxmox VM ID (default: 250)")
    parser.add_argument("--once", default=None, help="Send a single prompt and exit")
    parser.add_argument(
        "--trio",
        default=None,
        metavar="TASK",
        help="Run the deterministic /trio pipeline (254 spec, 253 code, pytest, 254 review) and exit",
    )
    parser.add_argument("--raw", action="store_true", help="Disable Markdown rendering and show raw output")
    parser.add_argument(
        "--no-auto-render",
        action="store_true",
        help="Disable automatic full Rich Markdown post-render after each reply",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Idle serial stall timeout in seconds; overrides the per-VM default "
        "(120 s, 600 s for VM 255)",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=None,
        help="Initial sampling temperature (0.0 = greedy, e.g. 0.7 = varied)",
    )
    parser.add_argument(
        "--topp",
        type=float,
        default=None,
        help="Initial top-p nucleus threshold (default in OS: 0.95)",
    )
    parser.add_argument(
        "--seed",
        default=None,
        help="Initial RNG seed (<uint64> or 'random')",
    )
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors")
    parser.add_argument("--install-font", action="store_true", help="Install Obel Mono font and exit")
    parser.add_argument("--mock", action="store_true", help="Use offline mock transport instead of SSH")
    parser.add_argument("--no-tools", action="store_true", help="Disable local tool calling")
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Auto-approve mutating local tools (write_file, powershell)",
    )
    parser.add_argument(
        "--tool-bytes",
        type=int,
        default=None,
        help="Max bytes of one tool result sent to the model (default: per VM, 760 for VM 250, else 2048)",
    )
    parser.add_argument(
        "--cwd",
        default=None,
        help="Working directory for local tools (default: current directory)",
    )
    parser.add_argument(
        "--workflow",
        choices=["on", "fast", "off"],
        default="on",
        help="Multi-round agentic workflow mode (default: on)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum workflow attempts per prompt (default: 3)",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="Initial system prompt synced to the active VM (default: role-tailored per VM)",
    )
    parser.add_argument(
        "--no-system",
        action="store_true",
        help="Disable system prompt (/system off)",
    )
    parser.add_argument(
        "--no-coop",
        action="store_true",
        help="Disable inter-VM cooperation (ask_vm / ask_coder)",
    )
    parser.add_argument(
        "--mode",
        choices=["trio", "superman"],
        default=None,
        help="Switch Proxmox VM group mode on startup (trio or superman)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_utf8_console()
    args = build_parser().parse_args(argv)

    if args.install_font:
        try:
            from .font_setup import install_obel_mono  # type: ignore[import-not-found]
        except ImportError:
            print(
                "font_setup module is not available yet; install Obel Mono manually.",
                file=sys.stderr,
            )
            return 1
        install_obel_mono()
        return 0

    proxmox = (
        MockProxmoxController(host=args.host, user=args.user)
        if args.mock
        else ProxmoxController(host=args.host, user=args.user)
    )
    transport = (
        MockTransport(host=args.host, user=args.user, vmid=args.vmid, proxmox=proxmox)
        if args.mock
        else BareMetalSerialTransport(
            host=args.host,
            user=args.user,
            vmid=args.vmid,
            timeout=max(5.0, args.timeout) if args.timeout is not None else None,
        )
    )
    if args.no_system:
        system_prompt = ""
    elif args.system is not None:
        system_prompt = args.system
    else:
        system_prompt = SYSTEM_PROMPT_AUTO
    app = AiosReplApp(
        transport=transport,
        raw_mode=args.raw,
        no_color=args.no_color,
        tools_enabled=not args.no_tools,
        auto_approve=args.auto_approve,
        cwd=Path(args.cwd) if args.cwd else None,
        workflow_mode=args.workflow,
        max_retries=max(1, args.max_retries),
        auto_render=not args.no_auto_render,
        init_temp=args.temp,
        init_topp=args.topp,
        init_seed=args.seed,
        system_prompt=system_prompt,
        coop_enabled=not args.no_coop,
        proxmox=proxmox,
        tool_result_bytes=args.tool_bytes,
    )

    if args.mode:
        try:
            if not app.switch_mode(args.mode):
                return 1
        except Exception as exc:
            app.console.print(f"[red]Chyba přepnutí režimu '{args.mode}': {exc}[/red]")
            return 1

    if args.trio is not None:
        return app.run_trio_once(args.trio)
    if args.once is not None:
        return app.run_once(args.once)
    return app.run_repl()


if __name__ == "__main__":
    raise SystemExit(main())
