# llm

Provider-neutral abstraction for language models.

## Structure

```text
llm/
├── client.py           # LLMClient Protocol, GroundedResult, GroundingUrl
├── tools.py            # Types for tool calling: ToolParam, ToolCall, ToolTurnResult
├── errors.py           # Error hierarchy
├── openai_client.py    # OpenAI implementation (raw SDK)
├── gemini_client.py    # Gemini grounding implementation (lazy import)
├── fake_client.py      # Deterministic fake for tests
├── logging_decorator.py # Logging wrapper for all clients
└── factory.py          # build_llm() — choice of client based on settings
```

## Protocol

```python
class LLMClient(Protocol):
    def complete(system: str, user: str, *, temperature: float) -> str
    def structured(system: str, user: str, schema: type[T], *, temperature: float) -> T
    def complete_with_tools(messages: list[dict], tools: list[ToolParam], ...) -> ToolTurnResult
    def grounded_web_search(query: str, *, location: str | None) -> GroundedResult
    def extract_url_content(url: str, *, query: str | None) -> GroundedResult
```

The protocol ensures a uniform interface across different providers. Some clients may only implement a subset of methods (e.g., `GeminiClient` is grounding-only).

## Grounded Methods

Used for factual retrieval and URL extraction with citations.

```python
@dataclass(frozen=True, slots=True)
class GroundingUrl:
    url: str
    title: str | None

@dataclass(frozen=True, slots=True)
class GroundedResult:
    text: str
    grounding_urls: list[GroundingUrl]
```

### Support Matrix

| Client | `grounded_web_search` | `extract_url_content` | Notes |
|--------|----------------------|-----------------------|-------|
| `GeminiClient` | ✅ Real | ✅ Real | Uses Google Search / URL Context tools. |
| `OpenAIClient` | ❌ NotImplemented | ❌ NotImplemented | Use `GeminiClient` for grounding. |
| `FakeLLMClient` | ✅ Scripted | ✅ Scripted | Controlled via `grounded_queue` / `url_queue`. |
| `_RuntimeFakeLLMClient` | ✅ Default | ✅ Default | Returns safe empty results in fake mode. |

## GeminiClient

Specialized client for Google's grounding capabilities.

### Configuration

`GeminiClient` is constructed directly via `_build_gemini_search_llm` in the planner search backend, rather than through `build_llm()`. It does not support ADC (Application Default Credentials) via `GOOGLE_APPLICATION_CREDENTIALS`.

**Credential Resolution:**
1. `GOOGLE_API_KEY`: Comma-separated list of keys for rotation.
2. `GOOGLE_API_KEY_FALLBACK_N`: Sequential keys (N=1..32), stops at first gap.

### Behavior
- **Lazy Import**: `google-genai` is imported only during instantiation.
- **Rotation & Retry**: Automatically rotates through API keys on quota (429) or transient (5xx) errors.
- **Grounding-Only**: Methods like `complete()` or `structured()` raise `NotImplementedError`.
- **Unavailable**: Raises `GeminiUnavailableError` if keys are missing or the library is not installed.

## Tool Calling Types

```python
ToolParam(name, description, parameters)   # Tool definition (JSON Schema)
ToolCall(id, name, arguments)              # Single call from model
ToolTurnResult(text, tool_calls, assistant_message)  # Result of one agent turn
```

`assistant_message` is a dictionary ready to be appended to the message history.

## Errors

| Class | When |
|-------|------|
| `LLMTimeoutError` | Request timeout exceeded. |
| `LLMInvalidOutputError` | Response failed schema validation. |
| `GeminiUnavailableError` | Missing Gemini credentials or library. |
| `LLMError` | Any other provider-specific error. |

## Quick Start

```python
from venturescope.llm import build_llm
from venturescope.config import get_settings

# Standard OpenAI client
client = build_llm(get_settings())
reply = client.complete(system="You are helpful.", user="Hello")
```

For grounded search, use the planner's search factory which handles `GeminiClient` construction.
