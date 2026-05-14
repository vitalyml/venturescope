"""Tool definitions exposed to the router agent.

JSON Schema for each tool is auto-generated from the Pydantic argument
classes in :mod:`router.tool_args`. This keeps a single source of truth
for field names, types, constraints, and descriptions across (a) what
OpenAI's function-calling sees and (b) what dialog code validates on the
way in.

A small post-processor turns Pydantic's default schema (with ``$defs`` /
``$ref`` and ``title`` keys) into the flat shape OpenAI's tool API
expects. Dynamic bits the Pydantic model cannot encode at class-definition
time (e.g. the runtime list of loaded profile names) are patched in
after generation.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from venturescope.llm.tools import ToolParam
from venturescope.router.config import (
    MAX_ANSWER_OPTIONS,
    MIN_ANSWER_OPTIONS,
)
from venturescope.router.tool_args import (
    AskOpenArgs,
    AskUserArgs,
    ClassifyArgs,
    SubmitFinalAnswerArgs,
    SubmitUnresolvedArgs,
)


def _inline_refs(node: Any, defs: dict[str, Any]) -> Any:
    """Recursively replace ``$ref`` nodes with the referenced definition."""
    if isinstance(node, dict):
        if "$ref" in node:
            ref = node["$ref"]
            name = ref.rsplit("/", 1)[-1]
            return _inline_refs(defs.get(name, {}), defs)
        return {k: _inline_refs(v, defs) for k, v in node.items() if k != "$defs"}
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    return node


def _strip_keys(node: Any, keys: set[str]) -> Any:
    """Recursively remove decorative keys (``title``, etc.) from the schema."""
    if isinstance(node, dict):
        return {k: _strip_keys(v, keys) for k, v in node.items() if k not in keys}
    if isinstance(node, list):
        return [_strip_keys(item, keys) for item in node]
    return node


def _force_strict_objects(node: Any) -> None:
    """Add ``additionalProperties: false`` to every object-typed schema node."""
    if isinstance(node, dict):
        if node.get("type") == "object" and "additionalProperties" not in node:
            node["additionalProperties"] = False
        for value in node.values():
            _force_strict_objects(value)
    elif isinstance(node, list):
        for item in node:
            _force_strict_objects(item)


def _pydantic_to_openai_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic model to an OpenAI-compatible JSON Schema dict."""
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})
    inlined = _inline_refs(raw, defs)
    cleaned = _strip_keys(inlined, {"title", "$defs"})
    _force_strict_objects(cleaned)
    return cleaned


def _classify_schema(profile_names: list[str]) -> dict[str, Any]:
    """ClassifyArgs schema with dynamic ``profile_name`` enum patched in."""
    schema = _pydantic_to_openai_schema(ClassifyArgs)
    items = schema["properties"]["profile_scores"]["items"]
    items["properties"]["profile_name"]["enum"] = profile_names
    return schema


def _ask_user_schema() -> dict[str, Any]:
    """AskUserArgs schema with ``minItems`` enforced on the LLM side.

    The Pydantic class deliberately accepts an empty list so the dialog
    handler can inject default options for malformed agent output, but
    the LLM-facing schema must require ``minItems = MIN_ANSWER_OPTIONS``
    so OpenAI's structured output validates the call.
    """
    schema = _pydantic_to_openai_schema(AskUserArgs)
    schema["properties"]["options"]["minItems"] = MIN_ANSWER_OPTIONS
    schema["properties"]["options"]["maxItems"] = MAX_ANSWER_OPTIONS
    return schema


def build_tools(profile_names: list[str]) -> list[ToolParam]:
    """Build the router's OpenAI tool definitions for a given profile set."""
    return [
        ToolParam(
            name="classify",
            description=(
                "Classify a business idea into concrete revenue model profiles. "
                "Estimate a probability distribution across loaded profiles and reasoning."
            ),
            parameters=_classify_schema(profile_names),
        ),
        ToolParam(
            name="ask_user",
            description=(
                "Ask the user a short clarifying question with predefined answer options "
                "shown as buttons. Use when the answer is one of a small, enumerable set "
                "(e.g. B2B vs B2C, subscription vs one-time). "
                "The user may also type a custom answer."
            ),
            parameters=_ask_user_schema(),
        ),
        ToolParam(
            name="ask_open",
            description=(
                "Ask the user an open-ended question that requires a free-text description. "
                "Use instead of ask_user when no small set of options covers the answer — "
                "for example, asking what the product does, who the target customer is, or "
                "how the pricing works in their specific model."
            ),
            parameters=_pydantic_to_openai_schema(AskOpenArgs),
        ),
        ToolParam(
            name="submit_final_answer",
            description=(
                "Submit a resolved concrete revenue profile result. The final "
                "profiles and confidence are computed from the latest classifier "
                "distribution by the router controller."
            ),
            parameters=_pydantic_to_openai_schema(SubmitFinalAnswerArgs),
        ),
        ToolParam(
            name="submit_unresolved_answer",
            description=(
                "Finish without selecting a concrete revenue profile when the revenue "
                "scheme is not defined, insufficient, outside taxonomy, or the user "
                "chose to stop."
            ),
            parameters=_pydantic_to_openai_schema(SubmitUnresolvedArgs),
        ),
    ]
