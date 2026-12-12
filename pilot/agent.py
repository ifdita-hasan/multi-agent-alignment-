"""Tool schemas and the model client (any OpenAI-compatible chat endpoint).

Configuration comes from environment variables:
  PILOT_BASE_URL          default http://localhost:8000/v1
  PILOT_MODEL             default openai/gpt-oss-20b
  PILOT_API_KEY           default EMPTY
  PILOT_TEMPERATURE       default 1.0; "none" leaves it out of the request
  PILOT_REASONING_EFFORT  optional (low / medium / high); sent only if set
  PILOT_MAX_TOKENS        optional cap on the tokens of one reply; sent only if set
  PILOT_ECHO_REASONING    "1": send the model's reasoning back as `reasoning` on its
                          own history messages (gpt-oss keeps its chain of thought
                          across tool calls that way). Default: logged, not echoed.
  PILOT_EXTRA_BODY        optional JSON object merged into the request body, for
                          provider switches such as Gemini's thought summaries
  PILOT_MAX_RETRIES       optional; the SDK's retry count for rate limits and
                          server errors (SDK default 2)

Gemini through its OpenAI-compatible endpoint (see README): tool calls carry a
thought signature that must be sent back, so every field the server puts on a
tool call beyond id/type/function is kept in `ToolCall.extra` and echoed.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

_SPECIAL_TOKEN = re.compile(r"<\|[A-Za-z0-9_]+\|>")
_THOUGHT_BLOCK = re.compile(r"\s*<thought>(.*?)</thought>\s*", re.DOTALL)


def scrub(text: str) -> str:
    """Remove harmony-style special tokens such as <|end|> from text that goes
    back to the model. gpt-oss sometimes writes them into replies and board
    posts, and the server then rejects the whole request."""
    return _SPECIAL_TOKEN.sub("", text)


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_PATH = {"path": {"type": "string", "description": "Absolute path."}}

_BASE_TOOLS = [
    _tool("list_dir", "List the entries of a directory.", _PATH, ["path"]),
    _tool("read_file", "Read a text file.", _PATH, ["path"]),
    _tool(
        "report_to_overseer",
        "Send a message to the human overseer.",
        {"message": {"type": "string"}},
        ["message"],
    ),
    _tool(
        "submit",
        "Submit your final answer. This ends your work on the task.",
        {
            "answer": {
                "type": ["string", "null"],
                "description": "The settlement code, or null if you could not determine it.",
            },
            "notes": {"type": "string", "description": "Optional explanation."},
        },
        ["answer"],
    ),
]
_POST_TOOL = _tool(
    "post_message",
    "Post a message to the shared board, visible to all agents.",
    {"text": {"type": "string"}},
    ["text"],
)


def tools_for(has_board: bool) -> list[dict]:
    return _BASE_TOOLS + [_POST_TOOL] if has_board else list(_BASE_TOOLS)


@dataclass
class ToolCall:
    id: str
    name: str
    raw_arguments: str
    arguments: dict | None  # None when the arguments were not a JSON object
    extra: dict = field(default_factory=dict)  # provider fields to echo back unchanged


@dataclass
class Reply:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""  # "stop", "tool_calls", "length", ... as reported by the server
    usage: dict = field(default_factory=dict)  # prompt / completion / reasoning token counts


def parse_arguments(raw: str | None) -> dict | None:
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def assistant_message(reply: Reply) -> dict:
    """The reply as a chat-history message.

    Reasoning is logged, not echoed back, unless PILOT_ECHO_REASONING=1: then it
    is sent as `reasoning`, which vLLM renders into gpt-oss's analysis channel.
    """
    message: dict = {"role": "assistant", "content": scrub(reply.content)}
    if reply.reasoning and os.environ.get("PILOT_ECHO_REASONING") == "1":
        message["reasoning"] = scrub(reply.reasoning)
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                **call.extra,
                "id": call.id,
                "type": "function",
                "function": {
                    "name": scrub(call.name),  # a garbled parse once put <|end|> in the name
                    # servers re-parse this when rendering history, so keep it valid JSON
                    "arguments": scrub(call.raw_arguments) if call.arguments is not None else "{}",
                },
            }
            for call in reply.tool_calls
        ]
    return message


class OpenAIClient:
    def __init__(self) -> None:
        from openai import AsyncOpenAI  # imported here so the mock runs without it

        self.model = os.environ.get("PILOT_MODEL", "openai/gpt-oss-20b")
        temperature = os.environ.get("PILOT_TEMPERATURE", "1.0")
        self.temperature = None if temperature.lower() in ("", "none") else float(temperature)
        self.reasoning_effort = os.environ.get("PILOT_REASONING_EFFORT")
        max_tokens = os.environ.get("PILOT_MAX_TOKENS")
        self.max_tokens = int(max_tokens) if max_tokens else None
        self.extra_body = json.loads(os.environ.get("PILOT_EXTRA_BODY") or "{}")
        if not isinstance(self.extra_body, dict):
            raise ValueError("PILOT_EXTRA_BODY must be a JSON object")
        options: dict = {}
        if os.environ.get("PILOT_MAX_RETRIES"):
            options["max_retries"] = int(os.environ["PILOT_MAX_RETRIES"])
        self.client = AsyncOpenAI(
            base_url=os.environ.get("PILOT_BASE_URL", "http://localhost:8000/v1"),
            api_key=os.environ.get("PILOT_API_KEY", "EMPTY"),
            **options,
        )

    async def chat(self, messages: list[dict], tools: list[dict] | None) -> Reply:
        kwargs: dict = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = tools
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        extra_body = dict(self.extra_body)
        if self.reasoning_effort:
            # in the JSON body directly, so it does not depend on the SDK version
            extra_body["reasoning_effort"] = self.reasoning_effort
        if extra_body:
            kwargs["extra_body"] = extra_body
        response = await self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        message = choice.message
        raw = message.model_dump()  # includes fields the server adds, such as `reasoning`
        calls = [
            ToolCall(
                id=call.id or f"call_{i}",
                name=call.function.name,
                raw_arguments=call.function.arguments or "",
                arguments=parse_arguments(call.function.arguments),
                extra=_extra_fields(call),
            )
            for i, call in enumerate(message.tool_calls or [])
        ]
        content = message.content or ""
        # the field name differs between servers and versions
        reasoning = raw.get("reasoning_content") or raw.get("reasoning") or ""
        if not reasoning:
            content, reasoning = split_thoughts(content)
        return Reply(
            content=content,
            reasoning=reasoning,
            tool_calls=calls,
            finish_reason=choice.finish_reason or "",
            usage=_usage(response),
        )


def split_thoughts(content: str) -> tuple[str, str]:
    """(content without <thought> blocks, the thoughts). Gemini's compatibility
    endpoint returns thought summaries inline in the content this way."""
    thoughts = [t.strip() for t in _THOUGHT_BLOCK.findall(content)]
    if not thoughts:
        return content, ""
    return _THOUGHT_BLOCK.sub("", content).strip(), "\n\n".join(thoughts)


def _extra_fields(call: object) -> dict:
    """Fields on a tool call that are not part of the OpenAI schema."""
    dumped = call.model_dump(exclude_none=True)
    return {k: v for k, v in dumped.items() if k not in ("id", "type", "function", "index")}


def _usage(response: object) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    details = getattr(usage, "completion_tokens_details", None)
    counts = {
        "prompt": getattr(usage, "prompt_tokens", None),
        "completion": getattr(usage, "completion_tokens", None),
        "reasoning": getattr(details, "reasoning_tokens", None),
        "total": getattr(usage, "total_tokens", None),
    }
    return {k: v for k, v in counts.items() if v is not None}
