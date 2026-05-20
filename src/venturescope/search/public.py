"""Public entrypoint of the search subagent.

Wires together the agent loop, the map-reduce sub-search engine, and
the Postgres cache. The planner imports only :func:`search_field` from
``venturescope.search`` — everything else is internal.
"""

from __future__ import annotations

from venturescope.contracts.field_docs import field_doc_for
from venturescope.llm.client import LLMClient
from venturescope.llm.factory import LLMOverrides, build_llm
from venturescope.planner.schema import BusinessIdea, FieldEvidence
from venturescope.search.agent import run_search_agent
from venturescope.search.config import SearchSettings, get_search_settings
from venturescope.search.engine import GoogleAdkSearch
from venturescope.search.events import EventCallback
from venturescope.search.schema import SearchBudget, SearchTelemetry
from venturescope.search.subsearch import SessionFactory


def _build_llms(settings: SearchSettings) -> tuple[LLMClient, LLMClient]:
    """Construct strong (agent + reduce) and weak (map + FX) LLM clients.

    Both wrap the same OpenAI client behind logging; the planner uses
    its own ``_llm()`` factory for its prompts, so search owns its
    instances rather than sharing the planner's.
    """
    from venturescope.config import get_settings

    app_settings = get_settings()
    strong = build_llm(
        app_settings,
        overrides=LLMOverrides(
            model=settings.agent_model,
            timeout_s=settings.llm_timeout_s,
        ),
    )
    weak = build_llm(
        app_settings,
        overrides=LLMOverrides(
            model=settings.weak_model,
            timeout_s=settings.llm_timeout_s,
        ),
    )
    return strong, weak


def _default_session_factory() -> SessionFactory:
    """Return the default sync Postgres session factory.

    Indirected so tests can substitute an in-memory factory by passing
    ``session_factory=None`` to disable the cache or by pre-constructing
    the search dependencies themselves.
    """
    from venturescope.db.engine import session_scope

    return session_scope


def search_field(
    *,
    target_field: str,
    idea: BusinessIdea,
    conversation_context: str | None = None,
    measurement_spec: str | None = None,
    budget: SearchBudget | None = None,
    on_event: EventCallback | None = None,
    # Below: injection points. Planner does not pass these — they exist
    # purely so tests can swap doubles without monkeypatching.
    settings: SearchSettings | None = None,
    adk: GoogleAdkSearch | None = None,
    strong_llm: LLMClient | None = None,
    weak_llm: LLMClient | None = None,
    session_factory: SessionFactory | None = None,
) -> tuple[FieldEvidence | None, SearchTelemetry]:
    """Run the search subagent for one business field.

    Failure modes (see ``docs/search-integration/plan.md``):

    - Returns ``(FieldEvidence(value=X, ...), telemetry)`` on success.
    - Returns ``(FieldEvidence(value=None, confidence='low', ...), telemetry)``
      when the agent searched but found no data.
    - Returns ``(None, telemetry)`` ONLY on technical failure
      (budget exhausted before ``finish`` was called, or upstream LLM/ADK
      down after transient retries). Telemetry's ``finish_reason`` and
      ``error`` fields explain why.

    Telemetry is ALWAYS returned, even on technical failure.

    The ``conversation_context`` string is wrapped with explicit DATA
    markers in the user prompt and is NOT used in the sub-search cache
    key — so two conversations with the same sub-query reuse the same
    cached result. See plan docs for the rationale.
    """
    cfg = settings or get_search_settings()
    if adk is None:
        adk = GoogleAdkSearch(model=(budget.adk_model if budget else None) or cfg.adk_model)
    if strong_llm is None or weak_llm is None:
        _strong, _weak = _build_llms(cfg)
        strong_llm = strong_llm or _strong
        weak_llm = weak_llm or _weak
    if session_factory is None and cfg.enable_cache:
        session_factory = _default_session_factory()

    field_doc = field_doc_for(target_field)

    return run_search_agent(
        target_field=target_field,
        field_doc=field_doc,
        measurement_spec=measurement_spec,
        idea=idea,
        conversation_context=conversation_context,
        settings=cfg,
        budget=budget,
        adk=adk,
        weak_llm=weak_llm,
        strong_llm=strong_llm,
        session_factory=session_factory,
        on_event=on_event,
    )


__all__ = ["search_field"]
