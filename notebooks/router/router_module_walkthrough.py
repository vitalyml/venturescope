# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python (venturescope)
#     language: python
#     name: venturescope
# ---

# %% [markdown]
# # Router module walkthrough: live agent behavior
#
# Этот notebook показывает работу `venturescope.router` последовательно и использует **настоящий OpenAI client**, а не fake responses.
#
# Каждый вызов `run_agent_turn()` или `continue_router_dialog()` ниже делает реальный model call. Поведение агента может отличаться между запусками, поэтому выводы в ячейках показывают фактическое состояние текущего запуска.

# %% [markdown]
# ## 1. Imports, OpenAI client and display helpers
#
# Эта ячейка проверяет `OPENAI_API_KEY`, создает настоящий `OpenAI` client и объявляет функции для наглядного вывода состояния router-а.

# %%
from __future__ import annotations

import json
from typing import Any

import pandas as pd
from IPython.display import Markdown, display
from openai import OpenAI

from venturescope.config import get_settings
from venturescope.router import AnswerKind, RouterQuestion, RouterStep, RouterStepStatus, UserAnswer
from venturescope.router.agent import parse_tool_arguments, run_agent_turn
from venturescope.router.config import (
    DEFAULT_AGENT_MODEL,
    DEFAULT_CLASSIFIER_MODEL,
    LABEL_PROB_SMOOTHING,
)
from venturescope.router.dialog import continue_router_dialog, start_router_dialog
from venturescope.router.profiles import assign_profile_labels, build_profile_context, load_router_profiles
from venturescope.router.prompts import build_system_prompt
from venturescope.router.tools import build_tools

settings = get_settings()
if not settings.openai_api_key:
    raise RuntimeError("OPENAI_API_KEY is not configured. Put it in .env or the environment.")

openai_client = OpenAI(api_key=settings.openai_api_key)


def distribution_frame(distribution: dict[str, int] | None) -> pd.DataFrame:
    if not distribution:
        return pd.DataFrame(columns=["profile", "probability"])
    return pd.DataFrame(
        sorted(distribution.items(), key=lambda item: -item[1]),
        columns=["profile", "probability"],
    )


def message_frame(messages: list[dict[str, Any]], tail: int = 8) -> pd.DataFrame:
    rows = []
    for index, message in enumerate(messages[-tail:], start=max(len(messages) - tail, 0)):
        tool_names = [call["function"]["name"] for call in message.get("tool_calls", [])]
        content = message.get("content")
        if not isinstance(content, str):
            content = ""
        rows.append(
            {
                "idx": index,
                "role": message.get("role"),
                "tool_call_id": message.get("tool_call_id"),
                "tool_calls": ", ".join(tool_names),
                "content_preview": content[:220],
            }
        )
    return pd.DataFrame(rows)


def tool_call_frame(turn) -> pd.DataFrame:
    rows = []
    for call in turn.tool_calls:
        args = parse_tool_arguments(call)
        rows.append(
            {
                "id": call.id,
                "name": call.name,
                "arguments": json.dumps(args, ensure_ascii=False, indent=2),
            }
        )
    return pd.DataFrame(rows)


def step_frame(step: RouterStep) -> pd.DataFrame:
    result = step.result
    question = step.question
    return pd.DataFrame(
        [
            {
                "status": step.status,
                "question": question.text if question else None,
                "question_reason": question.reason if question else None,
                "result_error": result.error if result else None,
                "selected_profiles": [p.profile_name for p in result.selected_profiles] if result else None,
                "agent_confidence": result.agent_confidence if result else None,
                "needs_classification": step.session.needs_classification,
                "question_count": step.session.question_count,
                "iteration_count": step.session.iteration_count,
            }
        ]
    )


def question_options_frame(question: RouterQuestion | None) -> pd.DataFrame:
    if question is None:
        return pd.DataFrame(columns=["id", "label"])
    return pd.DataFrame([option.model_dump() for option in question.options])


def choose_demo_answer(question: RouterQuestion) -> UserAnswer | str:
    """Demo policy for repeatable notebook execution; edit this if you want a different path."""
    priority_keywords = ["комис", "подпис", "заказ", "запис", "разовая"]
    for keyword in priority_keywords:
        for option in question.options:
            if keyword in option.label.lower():
                return UserAnswer(kind=AnswerKind.OPTION, option_id=option.id)
    if question.options:
        return UserAnswer(kind=AnswerKind.OPTION, option_id=question.options[0].id)
    return "Нужна модель монетизации через подписку и комиссию с заказов."


def answer_label(question: RouterQuestion, answer: UserAnswer | str) -> str:
    if isinstance(answer, str):
        return answer
    by_id = {option.id: option.label for option in question.options}
    return by_id.get(answer.option_id or "", answer.model_dump_json())


def advance_with_demo_answer(step: RouterStep) -> RouterStep:
    if step.status != RouterStepStatus.QUESTION or step.question is None:
        print("No active question; nothing to answer.")
        return step
    answer = choose_demo_answer(step.question)
    print("Answering:", answer_label(step.question, answer))
    return continue_router_dialog(step.session, answer, client=openai_client)

{
    "agent_model": DEFAULT_AGENT_MODEL,
    "classifier_model": DEFAULT_CLASSIFIER_MODEL,
    "has_openai_api_key": bool(settings.openai_api_key),
}

# %% [markdown]
# ## 2. `profiles.py`: load concrete revenue profiles
#
# `profiles.py` читает JSON-профили из `src/venturescope/schema/profiles`, исключает `generic` и назначает single-token labels для classifier.

# %%
profiles = load_router_profiles()
label_to_profile = assign_profile_labels(profiles)
profile_context = build_profile_context(profiles)

pd.DataFrame(
    [
        {
            "label": label,
            "profile": profile_name,
            "display_name": next(profile.display_name for profile in profiles if profile.name == profile_name),
            "description": next(profile.description for profile in profiles if profile.name == profile_name),
        }
        for label, profile_name in label_to_profile.items()
    ]
)

# %% [markdown]
# ## 3. `tools.py`: tool contract exposed to the real agent
#
# В этом контракте нет `log_decision`: объяснения лежат внутри рабочих действий (`ask_user.reason`, `submit_final_answer.reasoning`).

# %%
tools = build_tools(list(label_to_profile.values()))

pd.DataFrame(
    [
        {
            "tool": tool["function"]["name"],
            "required": ", ".join(tool["function"]["parameters"]["required"]),
            "properties": ", ".join(tool["function"]["parameters"]["properties"]),
        }
        for tool in tools
    ]
)

# %%
ask_user_schema = next(tool for tool in tools if tool["function"]["name"] == "ask_user")
ask_user_schema["function"]["parameters"]

# %% [markdown]
# ## 4. `prompts.py`: actual system prompt text
#
# Prompt задает порядок: `classify` для первичной оценки, `ask_user` при неясности, после ответа пользователя снова `classify`, затем `submit_final_answer`.

# %%
system_prompt = build_system_prompt(
    profile_context=profile_context,
    profile_names=list(label_to_profile.values()),
    profile_count=len(label_to_profile),
    max_questions=3,
    label_prob_smoothing=LABEL_PROB_SMOOTHING,
)

display(Markdown("```text\n" + system_prompt + "\n```"))

# %% [markdown]
# ## 5. `dialog.start_router_dialog`: initialize session
#
# Измените `initial_idea`, если хотите прогнать другой пример. Сама ячейка еще не вызывает модель.

# %%
initial_idea = "Telegram-бот помогает бизнесам принимать заказы от клиентов"

session = start_router_dialog(
    initial_idea,
    max_questions=3,
    agent_model=DEFAULT_AGENT_MODEL,
    classifier_model=DEFAULT_CLASSIFIER_MODEL,
)

pd.DataFrame(
    [
        {
            "initial_idea": session.initial_idea,
            "messages": len(session.messages),
            "tools": len(session.tools),
            "needs_classification": session.needs_classification,
            "last_distribution": session.last_distribution,
            "question_count": session.question_count,
        }
    ]
)

# %%
message_frame(session.messages, tail=2)

# %% [markdown]
# ## 6. `agent.py`: one real agent turn, without executing tools
#
# Эта ячейка делает настоящий вызов agent model через `run_agent_turn()`. Она показывает, какой tool call агент хочет сделать, но не исполняет его и не меняет `session`. Для полного dialog-loop следующая секция стартует свежую session.

# %%
agent_preview_turn = run_agent_turn(session, openai_client)

tool_call_frame(agent_preview_turn)

# %% [markdown]
# ## 7. `dialog.continue_router_dialog`: first real dialog step
#
# Теперь запускаем полный контроллер. Внутри он может сделать несколько реальных model calls: agent -> classifier -> agent, пока не вернет question/result/error.

# %%
session = start_router_dialog(
    initial_idea,
    max_questions=3,
    agent_model=DEFAULT_AGENT_MODEL,
    classifier_model=DEFAULT_CLASSIFIER_MODEL,
)

step = continue_router_dialog(session, client=openai_client)
session = step.session

step_frame(step)

# %%
display(Markdown("### Current classifier distribution"))
display(distribution_frame(session.last_distribution))

display(Markdown("### Current question options"))
display(question_options_frame(step.question))

display(Markdown("### Recent OpenAI message history"))
display(message_frame(session.messages, tail=10))

# %% [markdown]
# ## 8. Answer current question and continue
#
# Эта ячейка использует `choose_demo_answer()` для воспроизводимого запуска notebook-а. Для ручной проверки можно заменить `answer = choose_demo_answer(...)` на свой `UserAnswer(...)` или строку.

# %%
if step.status == RouterStepStatus.QUESTION and step.question is not None:
    answer = choose_demo_answer(step.question)
    print("Chosen answer:", answer_label(step.question, answer))
    step = continue_router_dialog(step.session, answer, client=openai_client)
    session = step.session
else:
    print("No question to answer.")

step_frame(step)

# %%
display(Markdown("### Classifier distribution after this step"))
display(distribution_frame(session.last_distribution))

display(Markdown("### Question options, if agent asked another question"))
display(question_options_frame(step.question))

display(Markdown("### Recent message history"))
display(message_frame(session.messages, tail=10))

# %% [markdown]
# ## 9. Continue once more if the real agent asks another question
#
# Реальный агент может завершить после одного вопроса или задать еще один. Эта ячейка безопасно делает следующий шаг только если есть активный вопрос.

# %%
if step.status == RouterStepStatus.QUESTION and step.question is not None:
    answer = choose_demo_answer(step.question)
    print("Chosen answer:", answer_label(step.question, answer))
    step = continue_router_dialog(step.session, answer, client=openai_client)
    session = step.session
else:
    print("No question to answer.")

step_frame(step)

# %%
display(Markdown("### Classifier distribution after this step"))
display(distribution_frame(session.last_distribution))

display(Markdown("### Question options, if any"))
display(question_options_frame(step.question))

display(Markdown("### Recent message history"))
display(message_frame(session.messages, tail=10))

# %% [markdown]
# ## 10. Final result, if complete
#
# Если агент завершил работу, здесь виден финальный `RouterResult`. Если статус все еще `question`, можно повторить предыдущую пару ячеек или ответить вручную.

# %%
if step.result is None:
    display(Markdown("Router is not complete yet. Current status: `{}`".format(step.status)))
else:
    display(Markdown("### Selected profiles"))
    display(pd.DataFrame([profile.model_dump() for profile in step.result.selected_profiles]))

    display(Markdown("### All classifier probabilities"))
    display(distribution_frame(step.result.all_profile_probabilities))

    display(Markdown("### Final reasoning"))
    display(Markdown(step.result.reasoning))

    display(Markdown("### Dialogue"))
    display(pd.DataFrame([turn.model_dump() for turn in step.result.dialogue]))
