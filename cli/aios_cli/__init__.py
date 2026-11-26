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
from .workflow import (
    TaskHints,
    build_llm_sanity_prompt,
    build_retry_prompt,
    detect_task_hints,
    deterministic_sanity_check,
    parse_llm_sanity_verdict,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BareMetalSerialTransport",
    "MockTransport",
    "TaskHints",
    "ToolCall",
    "ToolExecutor",
    "ToolResult",
    "ToolSpec",
    "TurnResult",
    "TurnStats",
    "build_llm_sanity_prompt",
    "build_retry_prompt",
    "build_tool_primer",
    "detect_task_hints",
    "deterministic_sanity_check",
    "format_tool_result_for_model",
    "parse_llm_sanity_verdict",
    "parse_stats_lines",
    "parse_tool_calls",
    "prepare_serial_line",
]
