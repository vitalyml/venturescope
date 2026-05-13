"""Unit tests for ``GoogleAdkSearch`` and ``GoogleGenaiSearch``.

All tests run fully offline: ADK + ``google.genai`` surfaces are replaced via
``sys.modules`` injection before backend construction. No network calls.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import types
from collections.abc import AsyncIterator
from typing import Any

import pytest

_ADK_SYNTHESIS_URL = "https://gemini.google.com/"
_PER_HIT_CONTENT_CHARS = 8_000


# ---------------------------------------------------------------------------
# Fake ADK / genai surfaces installed into ``sys.modules``
# ---------------------------------------------------------------------------


class _FakeSessionService:
    async def create_session(self, *, app_name: str, user_id: str) -> Any:
        return types.SimpleNamespace(id="session-1")


class _FakeInMemoryRunner:
    """Captures the agent + replays a queue of events per call to ``run_async``."""

    instances: list[_FakeInMemoryRunner] = []

    def __init__(self, *, agent: Any, app_name: str) -> None:
        self.agent = agent
        self.app_name = app_name
        self.session_service = _FakeSessionService()
        self.prompts: list[str] = []
        # Each call to run_async pops one batch from this queue.
        self.event_batches: list[list[Any]] = []
        # Optional exception to raise on next run_async call.
        # If set to a list, each call pops the next element (None = no raise).
        self.raise_exc: BaseException | list[BaseException | None] | None = None
        _FakeInMemoryRunner.instances.append(self)

    def queue(self, events: list[Any]) -> None:
        self.event_batches.append(events)

    def _next_exc(self) -> BaseException | None:
        if isinstance(self.raise_exc, list):
            return self.raise_exc.pop(0) if self.raise_exc else None
        return self.raise_exc

    async def run_async(
        self, *, user_id: str, session_id: str, new_message: Any
    ) -> AsyncIterator[Any]:
        prompt = new_message.parts[0].text
        self.prompts.append(prompt)
        exc = self._next_exc()
        if exc is not None:
            raise exc
        batch = self.event_batches.pop(0) if self.event_batches else []
        for event in batch:
            yield event


class _FakeAgent:
    instances: list[_FakeAgent] = []

    def __init__(self, *, name: str, model: str, instruction: str, tools: list[Any]) -> None:
        self.name = name
        self.model = model
        self.instruction = instruction
        self.tools = tools
        _FakeAgent.instances.append(self)


def _make_part(text: str) -> Any:
    return types.SimpleNamespace(text=text)


def _make_content(*, role: str, parts: list[Any]) -> Any:
    return types.SimpleNamespace(role=role, parts=parts)


def _make_grounding_event(text: str, urls: list[tuple[str, str]]) -> Any:
    chunks = [types.SimpleNamespace(web=types.SimpleNamespace(uri=u, title=t)) for (u, t) in urls]
    return types.SimpleNamespace(
        content=types.SimpleNamespace(parts=[_make_part(text)] if text else []),
        grounding_metadata=types.SimpleNamespace(grounding_chunks=chunks),
    )


def _make_text_event(text: str) -> Any:
    return types.SimpleNamespace(
        content=types.SimpleNamespace(parts=[_make_part(text)]),
        grounding_metadata=None,
    )


# ---------------------------------------------------------------------------
# Module installation / teardown
# ---------------------------------------------------------------------------


_INSTALLED_MODULE_NAMES = (
    "google",
    "google.adk",
    "google.adk.agents",
    "google.adk.runners",
    "google.adk.tools",
    "google.genai",
    "google.genai.types",
)


class _FakeModule(types.ModuleType):
    """``ModuleType`` subclass that accepts arbitrary attributes without type-check noise."""

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)


def _new_module(name: str) -> Any:
    return _FakeModule(name)


def _install_fake_modules(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install fake ``google.adk`` + ``google.genai`` packages into ``sys.modules``.

    Returns a dict of references the tests need (Agent, Runner, types, etc.).
    """
    _FakeAgent.instances = []
    _FakeInMemoryRunner.instances = []

    google_pkg = _new_module("google")
    google_pkg.__path__ = []

    adk_pkg = _new_module("google.adk")
    adk_pkg.__path__ = []

    agents_mod = _new_module("google.adk.agents")
    agents_mod.Agent = _FakeAgent

    runners_mod = _new_module("google.adk.runners")
    runners_mod.InMemoryRunner = _FakeInMemoryRunner

    fake_google_search = object()
    fake_url_context = object()
    tools_mod = _new_module("google.adk.tools")
    tools_mod.google_search = fake_google_search
    tools_mod.url_context = fake_url_context

    genai_pkg = _new_module("google.genai")
    genai_pkg.__path__ = []

    class _FakeGoogleSearchTool:
        def __init__(self) -> None:
            pass

    class _FakeUrlContextTool:
        def __init__(self) -> None:
            pass

    class _FakeTool:
        def __init__(
            self,
            google_search: Any | None = None,
            url_context: Any | None = None,
        ) -> None:
            self.google_search = google_search
            self.url_context = url_context

    class _FakeGenerateContentConfig:
        def __init__(self, *, tools: list[Any]) -> None:
            self.tools = tools

    types_mod = _new_module("google.genai.types")
    types_mod.Content = _make_content
    types_mod.Part = _make_part
    types_mod.GoogleSearch = _FakeGoogleSearchTool
    types_mod.UrlContext = _FakeUrlContextTool
    types_mod.Tool = _FakeTool
    types_mod.GenerateContentConfig = _FakeGenerateContentConfig

    genai_pkg.types = types_mod

    class _FakeGenaiClient:
        instances: list[_FakeGenaiClient] = []

        def __init__(self, *, api_key: str) -> None:
            self.api_key = api_key
            self.models = _FakeModels()
            _FakeGenaiClient.instances.append(self)

    class _FakeModels:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.responses: list[Any] = []
            # If a list, each call pops the next element (None = no raise).
            self.raise_exc: BaseException | list[BaseException | None] | None = None

        def _next_exc(self) -> BaseException | None:
            if isinstance(self.raise_exc, list):
                return self.raise_exc.pop(0) if self.raise_exc else None
            return self.raise_exc

        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            self.calls.append({"model": model, "contents": contents, "config": config})
            exc = self._next_exc()
            if exc is not None:
                raise exc
            if not self.responses:
                return types.SimpleNamespace(text="", candidates=[])
            return self.responses.pop(0)

    _FakeGenaiClient.instances = []
    genai_pkg.Client = _FakeGenaiClient

    google_pkg.adk = adk_pkg
    google_pkg.genai = genai_pkg
    adk_pkg.agents = agents_mod
    adk_pkg.runners = runners_mod
    adk_pkg.tools = tools_mod

    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.adk", adk_pkg)
    monkeypatch.setitem(sys.modules, "google.adk.agents", agents_mod)
    monkeypatch.setitem(sys.modules, "google.adk.runners", runners_mod)
    monkeypatch.setitem(sys.modules, "google.adk.tools", tools_mod)
    monkeypatch.setitem(sys.modules, "google.genai", genai_pkg)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)

    return {
        "Agent": _FakeAgent,
        "Runner": _FakeInMemoryRunner,
        "google_search": fake_google_search,
        "url_context": fake_url_context,
        "Client": _FakeGenaiClient,
        "types_mod": types_mod,
    }


@pytest.fixture
def fake_google(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install fakes and ensure ``GOOGLE_API_KEY`` is set."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    return _install_fake_modules(monkeypatch)


def _import_search() -> Any:
    """Reload ``venturescope.planner.search`` to pick up the freshest module state."""
    return importlib.import_module("venturescope.planner.search")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_missing_api_key_raises_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    _install_fake_modules(monkeypatch)
    search = _import_search()
    with pytest.raises(search.GoogleAdkAuthError):
        search.GoogleAdkSearch(model="gemini-2.5-flash")


def test_adk_import_failure_raises_auth_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    # Make ``google.adk.agents`` import raise ImportError.
    for name in ("google.adk", "google.adk.agents", "google.adk.runners", "google.adk.tools"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    # Provide a ``google`` package that errors on ``.adk`` access.
    broken_google = _new_module("google")
    broken_google.__path__ = []
    monkeypatch.setitem(sys.modules, "google", broken_google)

    # Insert a finder that raises for ``google.adk.*`` imports.
    class _BlockingFinder:
        def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
            if name.startswith("google.adk"):
                raise ImportError(f"blocked {name}")
            return None

    monkeypatch.setattr(sys, "meta_path", [_BlockingFinder(), *sys.meta_path])

    search = _import_search()
    with pytest.raises(search.GoogleAdkAuthError):
        search.GoogleAdkSearch(model="gemini-2.5-flash")


def test_search_crawl_false_returns_single_synthetic_hit(
    fake_google: dict[str, Any],
) -> None:
    search = _import_search()
    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    # First runner is the search runner; second is the url-context runner.
    search_runner = fake_google["Runner"].instances[0]
    search_runner.queue(
        [
            _make_grounding_event(
                "Grounded synthesis answer.",
                [("https://example.com/a", "Example A")],
            )
        ]
    )
    result = backend.search("what is X?")
    assert len(result.hits) == 1
    hit = result.hits[0]
    # Synthesis hit URL is promoted from the gemini.google.com placeholder
    # to the first real grounding URL (so downstream observers attribute
    # extracted facts to a real domain, not the synthesis placeholder).
    assert hit.url == "https://example.com/a"
    assert hit.title == "ADK synthesis"
    assert "Grounded synthesis answer." in hit.content


def test_search_crawl_true_returns_synthetic_first_plus_per_url_hits(
    fake_google: dict[str, Any],
) -> None:
    search = _import_search()
    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=True)
    runners = fake_google["Runner"].instances
    search_runner = runners[0]
    url_runner = runners[1]
    search_runner.queue(
        [
            _make_grounding_event(
                "Grounded synthesis.",
                [
                    ("https://example.com/a", "Example A"),
                    ("https://example.com/a", "Duplicate A"),
                    ("https://example.com/b", "Example B"),
                ],
            )
        ]
    )
    url_runner.queue([_make_text_event("Content A")])
    url_runner.queue([_make_text_event("Content B")])

    result = backend.search("q")
    # Synthesis hit URL is promoted to the first real grounding URL.
    assert result.hits[0].url == "https://example.com/a"
    assert result.hits[0].title == "ADK synthesis"
    assert [h.url for h in result.hits[1:]] == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    assert result.hits[1].content == "Content A"
    assert result.hits[2].content == "Content B"
    assert result.hits[1].title == "Example A"
    assert result.hits[2].title == "Example B"


def test_search_crawl_true_skips_empty_url_context_results(
    fake_google: dict[str, Any],
) -> None:
    search = _import_search()
    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=True)
    runners = fake_google["Runner"].instances
    search_runner = runners[0]
    url_runner = runners[1]
    search_runner.queue(
        [
            _make_grounding_event(
                "synthesis",
                [
                    ("https://example.com/a", "A"),
                    ("https://example.com/b", "B"),
                ],
            )
        ]
    )
    url_runner.queue([_make_text_event("")])  # empty for /a -> skipped
    url_runner.queue([_make_text_event("Content B")])

    result = backend.search("q")
    # Synthesis URL is promoted to the first real grounding URL (https://example.com/a)
    # even though that URL itself was skipped as an empty url_context result.
    assert [h.url for h in result.hits] == ["https://example.com/a", "https://example.com/b"]


def test_content_truncated_to_per_hit_chars(fake_google: dict[str, Any]) -> None:
    search = _import_search()
    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    search_runner = fake_google["Runner"].instances[0]
    long_text = "x" * (_PER_HIT_CONTENT_CHARS + 500)
    search_runner.queue([_make_grounding_event(long_text, [])])
    result = backend.search("q")
    assert len(result.hits) == 1
    assert len(result.hits[0].content) == _PER_HIT_CONTENT_CHARS


def test_location_injected_into_prompt(fake_google: dict[str, Any]) -> None:
    search = _import_search()
    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    search_runner = fake_google["Runner"].instances[0]
    search_runner.queue([_make_grounding_event("answer", [])])
    backend.search("what is X?", location="usa")
    assert search_runner.prompts, "search runner should have been invoked"
    prompt = search_runner.prompts[0]
    assert prompt.startswith("Location: United States\n")
    assert "what is X?" in prompt


def test_runtime_error_returns_empty_result(
    fake_google: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    search = _import_search()
    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    search_runner = fake_google["Runner"].instances[0]
    search_runner.raise_exc = RuntimeError("boom")
    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")
    assert result.query == "q"
    assert result.hits == []
    assert any("Google ADK search failed" in rec.message for rec in caplog.records)


def test_log_hits_called_in_both_modes(
    fake_google: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    search = _import_search()
    calls: list[tuple[str, int]] = []

    def _spy(query: str, hits: list[Any]) -> None:
        calls.append((query, len(hits)))

    monkeypatch.setattr(search, "_log_hits", _spy)

    # crawl=False
    backend_false = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    fake_google["Runner"].instances[0].queue([_make_grounding_event("answer", [])])
    backend_false.search("q1")

    # crawl=True
    backend_true = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=True)
    # Two new runners were appended at indices 2 (search) and 3 (url).
    search_runner_t = fake_google["Runner"].instances[2]
    url_runner_t = fake_google["Runner"].instances[3]
    search_runner_t.queue([_make_grounding_event("answer", [("https://example.com/a", "A")])])
    url_runner_t.queue([_make_text_event("Content A")])
    backend_true.search("q2")

    queries = [c[0] for c in calls]
    assert "q1" in queries
    assert "q2" in queries


def test_empty_grounding_chunks_crawl_true(fake_google: dict[str, Any]) -> None:
    search = _import_search()
    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=True)
    runners = fake_google["Runner"].instances
    search_runner = runners[0]
    url_runner = runners[1]
    search_runner.queue([_make_grounding_event("answer", [])])
    result = backend.search("q")
    assert len(result.hits) == 1
    # No grounding URLs → synthesis hit URL stays at the gemini.google.com
    # placeholder (nothing real to promote it to).
    assert result.hits[0].url == _ADK_SYNTHESIS_URL
    # url_context runner must not be invoked when there are no URLs.
    assert url_runner.prompts == []


def test_genai_search_mirrors_adk_contract(fake_google: dict[str, Any]) -> None:
    search = _import_search()
    backend = search.GoogleGenaiSearch(model="gemini-2.5-flash", crawl=True)
    client = fake_google["Client"].instances[0]
    # Grounded-search response with two URLs.
    grounded_response = types.SimpleNamespace(
        text="Grounded synthesis.",
        candidates=[
            types.SimpleNamespace(
                grounding_metadata=types.SimpleNamespace(
                    grounding_chunks=[
                        types.SimpleNamespace(
                            web=types.SimpleNamespace(
                                uri="https://example.com/a", title="Example A"
                            )
                        ),
                        types.SimpleNamespace(
                            web=types.SimpleNamespace(
                                uri="https://example.com/b", title="Example B"
                            )
                        ),
                    ]
                )
            )
        ],
    )
    url_response_a = types.SimpleNamespace(text="Content A", candidates=[])
    url_response_b = types.SimpleNamespace(text="Content B", candidates=[])
    client.models.responses = [grounded_response, url_response_a, url_response_b]

    result = backend.search("q")
    # Synthesis URL is promoted to the first real grounding URL.
    assert result.hits[0].url == "https://example.com/a"
    assert result.hits[0].title == "ADK synthesis"
    assert [h.url for h in result.hits[1:]] == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    assert result.hits[1].content == "Content A"
    assert result.hits[2].content == "Content B"

    # Also smoke crawl=False using a fresh backend + client.
    backend_false = search.GoogleGenaiSearch(model="gemini-2.5-flash", crawl=False)
    client_false = fake_google["Client"].instances[1]
    client_false.models.responses = [grounded_response]
    result_false = backend_false.search("q2")
    assert len(result_false.hits) == 1
    assert result_false.hits[0].url == "https://example.com/a"


def test_genai_missing_api_key_raises_auth_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    _install_fake_modules(monkeypatch)
    search = _import_search()
    with pytest.raises(search.GoogleGenaiAuthError):
        search.GoogleGenaiSearch(model="gemini-2.5-flash")


def test_adk_rotates_to_fallback_key_on_quota_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "primary-key")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "fallback-key")
    fake = _install_fake_modules(monkeypatch)
    search = _import_search()

    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    runners = fake["Runner"].instances
    # First search runner raises quota error; rotation rebuilds runners,
    # so the next search runner serves a real grounded event.
    runners[0].raise_exc = RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")
    # After _build_runners() is called again, two more runners are appended.
    # We pre-queue an event on a callback by patching: simpler — observe state
    # after rotation by inspecting that os.environ was updated.
    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        # We can't pre-queue on a not-yet-created runner; instead, schedule
        # via a side-effect: rebuild creates fresh runners with empty queues.
        # The follow-up search call will yield no events, but it must succeed.
        result = backend.search("q")

    # After rotation, env var must point to the fallback key.
    import os as _os

    assert _os.environ["GOOGLE_API_KEY"] == "fallback-key"
    # Two pairs of runners should now exist (initial + rebuilt).
    assert len(fake["Runner"].instances) == 4
    assert any("rotating to fallback" in rec.message for rec in caplog.records)
    # Empty response from rebuilt runner is fine — synthesis hit still emitted.
    assert result.query == "q"


def test_adk_no_fallback_when_only_one_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "primary-key")
    monkeypatch.delenv("GOOGLE_API_KEY_FALLBACK", raising=False)
    fake = _install_fake_modules(monkeypatch)
    search = _import_search()

    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    fake["Runner"].instances[0].raise_exc = RuntimeError("429 RESOURCE_EXHAUSTED")
    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")

    assert result.hits == []
    assert not any("rotating to fallback" in rec.message for rec in caplog.records)


def test_genai_rotates_to_fallback_key_on_quota_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "primary-key")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "fallback-key")
    fake = _install_fake_modules(monkeypatch)
    search = _import_search()

    backend = search.GoogleGenaiSearch(model="gemini-2.5-flash", crawl=False)
    clients = fake["Client"].instances
    assert len(clients) == 1
    assert clients[0].api_key == "primary-key"

    # Primary client raises quota error; rotation builds a new client with the
    # fallback key, and the retry produces a benign empty response.
    clients[0].models.raise_exc = RuntimeError("PERMISSION_DENIED quota exceeded")
    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")

    assert len(fake["Client"].instances) == 2
    assert fake["Client"].instances[1].api_key == "fallback-key"
    assert any("rotating to fallback" in rec.message for rec in caplog.records)
    assert result.query == "q"


def test_non_auth_error_does_not_rotate(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "primary-key")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "fallback-key")
    fake = _install_fake_modules(monkeypatch)
    search = _import_search()

    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    fake["Runner"].instances[0].raise_exc = RuntimeError("network unreachable")
    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")

    assert result.hits == []
    # Only the initial pair of runners exists — no rotation happened.
    assert len(fake["Runner"].instances) == 2
    assert not any("rotating to fallback" in rec.message for rec in caplog.records)


def test_model_is_required_kwarg() -> None:
    search = _import_search()
    adk_sig = inspect.signature(search.GoogleAdkSearch)
    genai_sig = inspect.signature(search.GoogleGenaiSearch)
    assert adk_sig.parameters["model"].default is inspect.Parameter.empty
    assert genai_sig.parameters["model"].default is inspect.Parameter.empty
    # Constructing without ``model`` raises TypeError.
    with pytest.raises(TypeError):
        search.GoogleAdkSearch(api_key="dummy")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        search.GoogleGenaiSearch(api_key="dummy")  # type: ignore[call-arg]


def test_model_passed_through_to_agent(fake_google: dict[str, Any]) -> None:
    search = _import_search()
    backend = search.GoogleAdkSearch(model="gemini-2.5-pro", api_key="dummy")
    # Both agents (search + url-context) must receive the configured model.
    agents = fake_google["Agent"].instances
    assert len(agents) >= 2
    assert all(agent.model == "gemini-2.5-pro" for agent in agents[:2])
    assert backend.model == "gemini-2.5-pro"
    assert backend.crawl is False

    # And for GoogleGenaiSearch the model propagates to generate_content calls.
    genai_backend = search.GoogleGenaiSearch(model="gemini-2.5-pro", api_key="dummy")
    client = fake_google["Client"].instances[0]
    client.models.responses = [
        types.SimpleNamespace(text="answer", candidates=[]),
    ]
    genai_backend.search("q")
    assert client.models.calls, "generate_content should have been invoked"
    assert client.models.calls[0]["model"] == "gemini-2.5-pro"


# ---------------------------------------------------------------------------
# ADR-0005: transient 5xx (503/UNAVAILABLE) retry + key rotation
# ---------------------------------------------------------------------------


def test_adk_per_url_extract_failure_keeps_synthesis_and_other_hits(
    fake_google: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """Per-URL ``url_context`` failures (e.g. 429 quota mid-loop) MUST NOT
    abort the whole search. The synthesis hit and any successfully-extracted
    URL hits must still be returned.

    Production bug observed locally: U+ref benchmark for ``avg_salary_monthly``
    hit a per-URL 429 after the grounded search synthesis succeeded → outer
    ``try`` caught the exception → SearchResult dropped to 0 hits.
    """
    search = _import_search()
    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=True)
    search_runner = fake_google["Runner"].instances[0]
    url_runner = fake_google["Runner"].instances[1]

    search_runner.queue(
        [
            _make_grounding_event(
                "Synthesis text.",
                [
                    (
                        "https://vertexaisearch.cloud.google.com/grounding-api-redirect/A",
                        "alpha.com",
                    ),
                    (
                        "https://vertexaisearch.cloud.google.com/grounding-api-redirect/B",
                        "beta.com",
                    ),
                    (
                        "https://vertexaisearch.cloud.google.com/grounding-api-redirect/C",
                        "gamma.com",
                    ),
                ],
            )
        ]
    )
    # url_runner is invoked 3 times. Make the middle call raise; outer ones
    # return real text. The fake runner does NOT pop a batch when raise_exc
    # fires, so we only queue 2 batches (alpha, gamma).
    url_runner.queue([_make_text_event("content for alpha")])
    url_runner.queue([_make_text_event("content for gamma")])
    url_runner.raise_exc = [
        None,
        RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded"),
        None,
    ]

    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")

    # Synthesis (URL promoted to alpha.com) + 2 successful URL hits = 3 total
    # (alpha + gamma, NOT beta).
    urls = [h.url for h in result.hits]
    # Synthesis URL is promoted to the first real grounding URL (alpha.com).
    # The gemini.google.com placeholder must NOT appear.
    assert "https://gemini.google.com/" not in urls
    assert urls.count("https://alpha.com/") == 2  # synthesis (promoted) + per-source
    assert "https://gamma.com/" in urls
    assert "beta.com" not in " ".join(urls)
    # No vertexaisearch redirect leaks through after the URL-resolver fix.
    assert all("vertexaisearch" not in u for u in urls)
    # The per-URL failure was logged but did not abort the search.
    assert any("url_context failed" in r.message for r in caplog.records)


def test_filter_anti_info_hits_drops_apology_content_keeps_synthesis() -> None:
    """Anti-info hits ('I apologize...', 'I am unable...', 'The provided URL
    does not seem to contain...') must be dropped from search results.

    The synthesis hit (url=ADK_SYNTHESIS_URL) is preserved unconditionally
    even if its own content is apologetic — synthesis may still summarize
    useful detail later in the blob.
    """
    search = _import_search()

    synthesis = search.SearchHit(
        title="ADK synthesis",
        url=search.ADK_SYNTHESIS_URL,
        content="I apologize, but the data is limited. However...",
    )
    apology = search.SearchHit(
        title="bad.com",
        url="https://bad.com/",
        content="I apologize, but the URL provided does not seem to contain...",
    )
    real = search.SearchHit(
        title="real.com",
        url="https://real.com/",
        content="Office coffee subscription costs €25 per seat per month in Belgrade.",
    )
    unable = search.SearchHit(
        title="unable.com",
        url="https://unable.com/",
        content="I am unable to extract the requested information from the provided URL.",
    )

    out = search._filter_anti_info_hits([synthesis, apology, real, unable])
    urls = [h.url for h in out]
    assert search.ADK_SYNTHESIS_URL in urls
    assert "https://real.com/" in urls
    assert "https://bad.com/" not in urls
    assert "https://unable.com/" not in urls


def test_promote_synthesis_url_swaps_in_first_real_grounding_url() -> None:
    """The synthesis hit's URL is replaced with the first real grounding
    URL so downstream observers attribute extracted facts to a real domain
    instead of ``https://gemini.google.com/``."""
    search = _import_search()

    synthesis = search.SearchHit(
        title="ADK synthesis",
        url=search.ADK_SYNTHESIS_URL,
        content="In Belgrade, prices range €25-€100 per office.",
    )
    real = search.SearchHit(
        title="caffico.rs",
        url="https://caffico.rs/",
        content="Plans starting at €30 per office.",
    )

    out = search._promote_synthesis_url(
        [synthesis, real],
        grounding_urls=["https://caffico.rs/", "https://otherdomain.rs/"],
    )

    # Synthesis-positioned hit now carries the real URL; per-source hit kept.
    assert out[0].url == "https://caffico.rs/"
    assert out[0].content == synthesis.content
    assert out[0].title == "ADK synthesis"
    assert out[1].url == "https://caffico.rs/"  # the original real hit


def test_promote_synthesis_url_noop_when_no_grounding_urls() -> None:
    search = _import_search()
    synthesis = search.SearchHit(title="ADK synthesis", url=search.ADK_SYNTHESIS_URL, content="...")
    out = search._promote_synthesis_url([synthesis], grounding_urls=[])
    assert out[0].url == search.ADK_SYNTHESIS_URL


def test_promote_synthesis_url_skips_synthesis_url_in_grounding_list() -> None:
    """If the grounding-URL list itself contains the synthesis placeholder,
    skip it — don't replace synthesis with synthesis."""
    search = _import_search()
    synthesis = search.SearchHit(title="ADK synthesis", url=search.ADK_SYNTHESIS_URL, content="...")
    out = search._promote_synthesis_url(
        [synthesis],
        grounding_urls=[search.ADK_SYNTHESIS_URL, "https://real.com/"],
    )
    assert out[0].url == "https://real.com/"


def test_is_hit_anti_info_classifies_common_prefixes() -> None:
    search = _import_search()
    assert search._is_hit_anti_info("I apologize, but the URL does not contain...")
    assert search._is_hit_anti_info("I am unable to extract the requested data")
    assert search._is_hit_anti_info("Sorry, the provided link did not yield content")
    assert search._is_hit_anti_info("The provided URL is generic e-commerce content")
    # Real content with numbers must NOT match.
    assert not search._is_hit_anti_info(
        "Office coffee plans typically cost €25 per seat per month."
    )
    assert not search._is_hit_anti_info("Belgrade offices charge between €250 and €500.")


def test_resolve_grounding_hit_url_prefers_title_domain() -> None:
    """When the URL is an opaque ``vertexaisearch.cloud.google.com`` redirect
    and ``title`` is a bare hostname (Gemini's grounding convention), surface
    ``https://<title>/`` as the hit URL so observers attribute evidence to
    the real domain rather than to the redirect token."""
    search = _import_search()
    resolve = search._resolve_grounding_hit_url

    redirect = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQ..."
    assert resolve(redirect, "caffico.rs") == "https://caffico.rs/"
    assert resolve(redirect, "Caffico.RS") == "https://caffico.rs/"
    assert resolve(redirect, "shop.caffico.rs") == "https://shop.caffico.rs/"

    # Non-hostname titles → leave redirect alone (caller can still skip it).
    assert resolve(redirect, "Coffee Subscription Plans") == redirect
    assert resolve(redirect, "") == redirect
    # Real (non-redirect) URLs are passed through verbatim regardless of title.
    real = "https://example.com/article"
    assert resolve(real, "example.com") == real


def test_is_google_auth_or_quota_error_detects_class_name_only_signal() -> None:
    """Some ADK exceptions (observed in production: ``_ResourceExhaustedError``)
    carry the quota signal in the class name, not the message body. The
    detector must catch them — otherwise the backend skips the fallback-key
    rotation and the user sees ``0 hits`` on a quota-exhausted day.
    """
    search = _import_search()

    class _ResourceExhaustedError(RuntimeError):
        """Mirrors the google.adk private exception class observed in prod."""

    # Body has no canonical token — just the mitigation docs URL fragment.
    exc = _ResourceExhaustedError(
        "\nOn how to mitigate this issue, please refer to:\n"
        "https://google.github.io/adk-docs/agents/models/google-gemini/#error-code-429"
    )
    assert search._is_google_auth_or_quota_error(exc)

    # Sanity: still catches the canonical body-only forms.
    assert search._is_google_auth_or_quota_error(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert search._is_google_auth_or_quota_error(RuntimeError("401 UNAUTHENTICATED"))
    assert search._is_google_auth_or_quota_error(RuntimeError("PERMISSION_DENIED quota"))
    # And does not false-positive on benign errors.
    assert not search._is_google_auth_or_quota_error(RuntimeError("network unreachable"))


def test_is_transient_unavailable_matches_5xx_and_unavailable() -> None:
    search = _import_search()

    class _ErrWithCode(RuntimeError):
        def __init__(self, msg: str, code: int) -> None:
            super().__init__(msg)
            self.code = code

    assert search._is_transient_unavailable(_ErrWithCode("boom", 503))
    assert search._is_transient_unavailable(_ErrWithCode("boom", 500))
    assert search._is_transient_unavailable(_ErrWithCode("boom", 504))
    assert search._is_transient_unavailable(RuntimeError("503 UNAVAILABLE high demand"))
    assert search._is_transient_unavailable(RuntimeError("Service Unavailable"))
    # Auth/quota and generic errors are NOT transient-unavailable.
    assert not search._is_transient_unavailable(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert not search._is_transient_unavailable(RuntimeError("401 UNAUTHENTICATED"))
    assert not search._is_transient_unavailable(RuntimeError("network unreachable"))


def test_adk_retries_once_on_same_key_after_503(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """First 503 triggers one retry on the same key; second call succeeds → no rotation."""
    monkeypatch.setenv("GOOGLE_API_KEY", "primary-key")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "fallback-key")
    fake = _install_fake_modules(monkeypatch)
    search = _import_search()
    # Skip the 2s sleep — we don't want real wall-clock delay in tests.
    monkeypatch.setattr(search.time, "sleep", lambda *_a, **_kw: None)

    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    runner = fake["Runner"].instances[0]
    # First call raises 503, second call succeeds (empty events).
    runner.raise_exc = [RuntimeError("503 UNAVAILABLE high demand"), None]

    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")

    # Same runner invoked twice — exactly one retry happened.
    assert len(runner.prompts) == 2
    # No rotation: only the initial pair of runners.
    assert len(fake["Runner"].instances) == 2
    assert not any("rotating" in rec.message for rec in caplog.records)
    assert any("transient" in rec.message.lower() for rec in caplog.records)
    assert result.query == "q"


def test_adk_rotates_after_persistent_503(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Persistent 503 on primary → after one retry, rotate to fallback and retry once."""
    monkeypatch.setenv("GOOGLE_API_KEY", "primary-key")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "fallback-key")
    fake = _install_fake_modules(monkeypatch)
    search = _import_search()
    monkeypatch.setattr(search.time, "sleep", lambda *_a, **_kw: None)

    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    primary_runner = fake["Runner"].instances[0]
    # Both calls on primary raise 503 (initial + retry).
    primary_runner.raise_exc = [
        RuntimeError("503 UNAVAILABLE"),
        RuntimeError("503 UNAVAILABLE"),
    ]

    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")

    # Rotation happened (2 more runners built on fallback key).
    assert len(fake["Runner"].instances) == 4
    import os as _os

    assert _os.environ["GOOGLE_API_KEY"] == "fallback-key"
    assert any("rotated" in rec.message.lower() for rec in caplog.records)
    # The fallback runner was invoked exactly once — no retry post-rotation.
    fallback_runner = fake["Runner"].instances[2]
    assert len(fallback_runner.prompts) == 1
    assert result.query == "q"


def test_adk_returns_empty_after_503_exhausts_single_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With one key only, after one retry on 503 the backend gives up."""
    monkeypatch.setenv("GOOGLE_API_KEY", "primary-key")
    monkeypatch.delenv("GOOGLE_API_KEY_FALLBACK", raising=False)
    fake = _install_fake_modules(monkeypatch)
    search = _import_search()
    monkeypatch.setattr(search.time, "sleep", lambda *_a, **_kw: None)

    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    runner = fake["Runner"].instances[0]
    runner.raise_exc = [
        RuntimeError("503 UNAVAILABLE"),
        RuntimeError("503 UNAVAILABLE"),
    ]

    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")

    assert result.hits == []
    assert len(runner.prompts) == 2  # initial + 1 retry, no more
    # No rotation possible — only one key configured.
    assert len(fake["Runner"].instances) == 2
    assert not any("rotated" in rec.message.lower() for rec in caplog.records)


def test_genai_retries_on_503(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """genai backend mirrors ADK retry behavior on transient errors."""
    monkeypatch.setenv("GOOGLE_API_KEY", "primary-key")
    monkeypatch.delenv("GOOGLE_API_KEY_FALLBACK", raising=False)
    fake = _install_fake_modules(monkeypatch)
    search = _import_search()
    monkeypatch.setattr(search.time, "sleep", lambda *_a, **_kw: None)

    backend = search.GoogleGenaiSearch(model="gemini-2.5-flash", crawl=False)
    client = fake["Client"].instances[0]
    # First call: 503, second call: success with empty body.
    client.models.raise_exc = [
        RuntimeError("503 UNAVAILABLE high demand"),
        None,
    ]

    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")

    assert len(client.models.calls) == 2
    assert result.query == "q"


# ---------------------------------------------------------------------------
# Multi-key fallback resolution (GOOGLE_API_KEY_FALLBACK / _2 / _3 / ...)
# ---------------------------------------------------------------------------


def test_resolve_keys_picks_up_numbered_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scanning collects FALLBACK + FALLBACK_2 + FALLBACK_3 in order, deduped."""
    monkeypatch.setenv("GOOGLE_API_KEY", "primary")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "fallback-1")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK_2", "fallback-2")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK_3", "fallback-3")
    search = _import_search()
    keys = search._resolve_google_api_keys(
        None,
        error_cls=search.GoogleAdkAuthError,
        backend_name="Google ADK",
    )
    assert keys == ["primary", "fallback-1", "fallback-2", "fallback-3"]


def test_resolve_keys_stops_at_first_missing_numbered_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scanning halts at the first missing FALLBACK_N (gaps not allowed)."""
    monkeypatch.setenv("GOOGLE_API_KEY", "primary")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "fallback-1")
    # _2 is missing; _3 must NOT be picked up.
    monkeypatch.delenv("GOOGLE_API_KEY_FALLBACK_2", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK_3", "fallback-3-orphan")
    search = _import_search()
    keys = search._resolve_google_api_keys(
        None,
        error_cls=search.GoogleAdkAuthError,
        backend_name="Google ADK",
    )
    assert keys == ["primary", "fallback-1"]


def test_resolve_keys_dedupes_across_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the same key is repeated across env vars, it appears only once."""
    monkeypatch.setenv("GOOGLE_API_KEY", "shared-key")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "shared-key")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK_2", "unique-2")
    search = _import_search()
    keys = search._resolve_google_api_keys(
        None,
        error_cls=search.GoogleAdkAuthError,
        backend_name="Google ADK",
    )
    assert keys == ["shared-key", "unique-2"]


def test_adk_rotates_through_three_keys_on_quota_exhaustion(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Persistent quota errors rotate primary → FALLBACK → FALLBACK_2 in order."""
    monkeypatch.setenv("GOOGLE_API_KEY", "key-primary")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", "key-fallback-1")
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK_2", "key-fallback-2")
    fake = _install_fake_modules(monkeypatch)
    search = _import_search()
    monkeypatch.setattr(search.time, "sleep", lambda *_a, **_kw: None)

    backend = search.GoogleAdkSearch(model="gemini-2.5-flash", crawl=False)
    # Each successive runner pair raises quota → rotate; the third pair succeeds.
    fake["Runner"].instances[0].raise_exc = RuntimeError("429 RESOURCE_EXHAUSTED")
    # After first rotation, runners 2 & 3 are built; trigger another quota on them.
    # We attach the next exception lazily by patching _rotate_key to seed runners.
    original_rotate = backend._rotate_key

    def _rotate_then_seed() -> bool:
        rotated = original_rotate()
        if rotated and len(fake["Runner"].instances) >= 4:
            # Only the FIRST fallback (key-fallback-1) raises again; the
            # second fallback (key-fallback-2) succeeds.
            if backend._active_idx == 1:
                fake["Runner"].instances[-2].raise_exc = RuntimeError("429 RESOURCE_EXHAUSTED")
        return rotated

    backend._rotate_key = _rotate_then_seed  # type: ignore[method-assign]

    with caplog.at_level("WARNING", logger="venturescope.planner.search"):
        result = backend.search("q")

    import os as _os

    assert _os.environ["GOOGLE_API_KEY"] == "key-fallback-2"
    # Two rotations took place — at least two warning messages mention it.
    rotation_logs = [r for r in caplog.records if "rotating to fallback" in r.message]
    assert len(rotation_logs) == 2
    assert result.query == "q"
