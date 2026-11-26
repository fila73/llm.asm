"""Interactive CLI client for bare-metal Qwen3-0.6B OS (`02-baremetal-os`)."""

from .transport import (
    BareMetalSerialTransport,
    MockTransport,
    TurnResult,
    TurnStats,
    parse_stats_lines,
    prepare_serial_line,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BareMetalSerialTransport",
    "MockTransport",
    "TurnResult",
    "TurnStats",
    "parse_stats_lines",
    "prepare_serial_line",
]
