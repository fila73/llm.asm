"""Interactive CLI client for bare-metal Qwen3-0.6B OS (`02-baremetal-os`)."""

from .tools import (
    ToolCall,
    ToolExecutor,
    ToolResult,
    ToolSpec,
    build_tool_primer,
    format_tool_result_for_model,
    parse_tool_calls,
)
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
    "ToolCall",
    "ToolExecutor",
    "ToolResult",
    "ToolSpec",
    "TurnResult",
    "TurnStats",
    "build_tool_primer",
    "format_tool_result_for_model",
    "parse_stats_lines",
    "parse_tool_calls",
    "prepare_serial_line",
]
