"""Client-only tool arguments: hidden from the model, set by the client.

jina_fetch_webpage_content takes a ``filter_context`` argument carrying the
target review's abstract fingerprint to the MCP server, so the server can check
the raw page BEFORE summarizing it (mcp_server/apis/jina_leak_guard.py). The
model must not see or set it:

* hide_internal_tool_args() removes it from the tool schema at connect time,
  so every provider's format_tools() advertises the same schema as before.
* apply_internal_tool_args() drops any model-supplied value and sets the
  client's own on every call.
"""

import copy
import json
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

JINA_TOOL = "jina_fetch_webpage_content"
INTERNAL_TOOL_ARGS: Dict[str, tuple] = {JINA_TOOL: ("filter_context",)}


def hide_internal_tool_args(tool: Any) -> None:
    """Remove client-only properties from an MCP tool's inputSchema in place."""
    hidden = INTERNAL_TOOL_ARGS.get(getattr(tool, "name", None))
    schema = getattr(tool, "inputSchema", None)
    if not hidden or not isinstance(schema, dict):
        return
    new_schema = copy.deepcopy(schema)
    props = new_schema.get("properties") or {}
    for arg in hidden:
        props.pop(arg, None)
    if isinstance(new_schema.get("required"), list):
        new_schema["required"] = [r for r in new_schema["required"] if r not in hidden]
    tool.inputSchema = new_schema


def filter_context_for(result_filter: Any) -> str:
    """JSON context for the server's pre-summary check ("" = no check)."""
    fingerprint = getattr(result_filter, "abstract_fingerprint", None)
    if not fingerprint:
        return ""
    return json.dumps({
        "doi": getattr(result_filter, "target_doi", None),  # for the score log only
        "abstract_fingerprint": list(fingerprint),
    })


def apply_internal_tool_args(
    tool_name: str, parsed_args: Dict[str, Any], result_filter: Optional[Any]
) -> None:
    """Drop model-supplied client-only args and set the client's values in place.

    Pass result_filter=None when filtering is disabled: the args are then
    removed and not set, so the server skips the check.
    """
    hidden = INTERNAL_TOOL_ARGS.get(tool_name)
    if not hidden or not isinstance(parsed_args, dict):
        return
    for arg in hidden:
        if arg in parsed_args:
            logger.warning("Dropping model-supplied internal argument %r for %s", arg, tool_name)
            parsed_args.pop(arg)
    if tool_name == JINA_TOOL:
        ctx = filter_context_for(result_filter)
        if ctx:
            parsed_args["filter_context"] = ctx
