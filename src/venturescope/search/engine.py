"""Thin sync adapter over :meth:`GeminiClient.grounded_web_search`.

The full ``GeminiBackedSearch`` (in ``planner/search.py``) is built for
the old single-observer flow: it copies the same synthesis text into
every hit and uses a title-as-hostname URL hack. The search subagent
needs neither — it does HEAD-based redirect resolution and fetches each
URL with lightpanda+trafilatura. So this module only exposes the raw
grounded call. All extraction logic lives in ``search/subsearch.py``.

The retry / lazy-import / API-key rotation infrastructure we want is
already inside :class:`GeminiClient` one level below; we get it for
free by using that class directly.
"""

from __future__ import annotations

from venturescope.llm.client import GroundedResult
from venturescope.search.config import get_search_settings

# Vertex grounding-redirect URLs surface as ``https://gemini.google.com/...`` —
# kept as a constant so callers can filter synthesis-only "sources" from
# user-facing attribution.
ADK_SYNTHESIS_URL = "https://gemini.google.com/"


class GoogleAdkSearch:
    """Sync interface for one grounded web-search call.

    Parameters mirror ``GeminiClient``: ``model`` defaults to
    ``SearchSettings.adk_model``, ``api_keys`` falls back to env when
    ``None``.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        api_keys: list[str] | None = None,
    ) -> None:
        # Lazy import — pulls google-genai only when search is actually used.
        from venturescope.config import get_settings
        from venturescope.llm.gemini_client import GeminiClient
        from venturescope.llm.logging_decorator import LoggingLLMClient

        resolved_model = model or get_search_settings().adk_model
        inner = GeminiClient(model=resolved_model, api_keys=api_keys)
        app_settings = get_settings()
        self._llm = LoggingLLMClient(
            inner, max_payload_chars=app_settings.llm_log_max_payload_chars
        )
        self._model = resolved_model

    @property
    def model(self) -> str:
        return self._model

    def grounded_search(
        self,
        query: str,
        *,
        location: str | None = None,
    ) -> GroundedResult:
        """Run one grounded web search.

        Returns the raw ``GroundedResult`` (synthesis ``text`` plus a
        list of ``grounding_urls``). Subsearch resolves the URLs via
        HEAD and fetches their content separately — this method does
        NO crawling or per-URL extraction.
        """
        return self._llm.grounded_web_search(query, location=location)


__all__ = ["ADK_SYNTHESIS_URL", "GoogleAdkSearch", "GroundedResult"]
