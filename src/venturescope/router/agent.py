"""High-level execution logic for one router LLM agent turn.

Разделение ответственности:
- dialog.py управляет пользовательским диалогом и состоянием RouterSession:
  pending question, ответы пользователя, финальный RouterResult.
- agent.py вызывает модель и возвращает нормализованный ToolTurnResult.
- classifier.py содержит helpers для нормализации agent-supplied profile_scores
  в percent-distribution и подсчёта high-confidence threshold.
"""

from __future__ import annotations

from venturescope.llm.client import LLMClient
from venturescope.llm.tools import ToolTurnResult
from venturescope.router.classifier import is_reasoning_model
from venturescope.router.config import (
    AGENT_TEMPERATURE,
    MAX_AGENT_COMPLETION_TOKENS,
    MAX_REASONING_COMPLETION_TOKENS,
)
from venturescope.router.models import RouterSession


def run_agent_turn(session: RouterSession, client: LLMClient) -> ToolTurnResult:
    """Call the LLM once and return a normalized agent turn.

    Функция не исполняет инструменты сама. Она только получает намерение агента.
    Исполнение инструментов остается в ``dialog.py``, потому что оно меняет
    состояние пользовательского диалога.
    """
    temperature = None if is_reasoning_model(session.agent_model) else AGENT_TEMPERATURE
    max_tokens = (
        MAX_REASONING_COMPLETION_TOKENS
        if is_reasoning_model(session.agent_model)
        else MAX_AGENT_COMPLETION_TOKENS
    )
    return client.complete_with_tools(
        session.messages,
        session.tools,
        temperature=temperature,
        max_tokens=max_tokens,
    )
