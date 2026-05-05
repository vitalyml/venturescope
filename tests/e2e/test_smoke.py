"""Playwright smoke tests against the live Streamlit app + real Postgres."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

from playwright.sync_api import Page, expect

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E2E_COMPOSE_FILE = PROJECT_ROOT / "infra/compose/docker-compose.e2e.yml"
E2E_DATABASE_URL = "postgresql+psycopg://venture:venture@localhost:5433/venturescope_e2e"
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
USER_MESSAGE = "I run a subscription SaaS with monthly billing"
HISTORY_MARKER = "[data-testid='history-loaded']"
CHAT_INPUT_TEXTAREA = "textarea[aria-label='Your message']"
CHAT_MESSAGE = "[data-testid='stChatMessage']"
ASSISTANT_AVATAR = "[data-testid='stChatMessageAvatarAssistant']"
USER_AVATAR = "[data-testid='stChatMessageAvatarUser']"

WAIT_REPLY_FN = (
    "() => Array.from(document.querySelectorAll(\"[data-testid='stChatMessage']\"))"
    ".some(m => m.querySelector(\"[data-testid='stChatMessageAvatarUser']\"))"
    " && Array.from(document.querySelectorAll(\"[data-testid='stChatMessage']\"))"
    ".some(m => m.querySelector(\"[data-testid='stChatMessageAvatarAssistant']\")"
    " && /price per unit/i.test(m.innerText)"
    " && m.innerText.includes('?'))"
)
WAIT_CHAT_INPUT_FOCUS_FN = (
    "() => {"
    "const el = document.querySelector(\"textarea[aria-label='Your message']\");"
    "return !!el && !el.disabled && document.activeElement === el;"
    "}"
)


def _wait_for_history_loaded(page: Page, timeout_ms: int = 15_000) -> None:
    page.locator(HISTORY_MARKER).first.wait_for(state="attached", timeout=timeout_ms)


def _send_message(page: Page, text: str) -> None:
    textarea = page.locator(CHAT_INPUT_TEXTAREA)
    textarea.wait_for(state="visible", timeout=10_000)
    textarea.click()
    textarea.fill(text)
    textarea.press("Enter")


def _last_assistant_text(page: Page) -> str:
    msgs = page.locator(f"{CHAT_MESSAGE}:has({ASSISTANT_AVATAR})").all()
    if not msgs:
        return ""
    return (msgs[-1].inner_text() or "").strip()


def _wait_for_assistant_reply(page: Page, timeout_ms: int = 30_000) -> str:
    page.wait_for_function(WAIT_REPLY_FN, timeout=timeout_ms)
    return _last_assistant_text(page)


def _wait_for_chat_input_focus(page: Page, timeout_ms: int = 10_000) -> None:
    page.wait_for_function(WAIT_CHAT_INPUT_FOCUS_FN, timeout=timeout_ms)


def _e2e_env() -> dict[str, str]:
    env = os.environ.copy()
    env["COMPOSE_FILE"] = str(E2E_COMPOSE_FILE)
    env["VENTURESCOPE_DATABASE_URL"] = E2E_DATABASE_URL
    return env


def test_new_chat_classify_and_ask(streamlit_server: str, page: Page) -> None:
    page.goto(streamlit_server)
    _wait_for_history_loaded(page)
    expect(page.get_by_text("VentureScope").first).to_be_visible(timeout=10_000)

    _send_message(page, USER_MESSAGE)
    last_text = _wait_for_assistant_reply(page)

    lower = last_text.lower()
    assert "price per unit" in lower, f"Expected 'price per unit' in reply: {last_text!r}"
    assert "?" in last_text, f"Expected a question mark in reply: {last_text!r}"

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", last_text) if s.strip()]
    questions = [s for s in sentences if s.endswith("?") and len(s) >= 15]
    assert questions, f"Expected an English question sentence (>=15 chars): {last_text!r}"


def test_no_russian_in_ui(streamlit_server: str, page: Page) -> None:
    page.goto(streamlit_server)
    _wait_for_history_loaded(page)
    _send_message(page, USER_MESSAGE)
    _wait_for_assistant_reply(page)

    content = page.content()
    match = CYRILLIC_RE.search(content)
    assert match is None, f"Cyrillic character found in UI: {match.group(0)!r}"


def test_turn_in_progress_disables_input(streamlit_server: str, page: Page) -> None:
    page.goto(streamlit_server)
    _wait_for_history_loaded(page)

    textarea = page.locator(CHAT_INPUT_TEXTAREA)
    textarea.wait_for(state="visible", timeout=10_000)
    textarea.click()
    textarea.fill(USER_MESSAGE)
    textarea.press("Enter")

    expect(textarea).to_be_disabled(timeout=500)
    _wait_for_assistant_reply(page, timeout_ms=10_000)
    expect(textarea).to_be_enabled(timeout=10_000)
    _wait_for_chat_input_focus(page)


def test_history_persists_across_reload(streamlit_server: str, page: Page) -> None:
    page.goto(streamlit_server)
    _wait_for_history_loaded(page)

    marker = page.locator(HISTORY_MARKER).first
    conv_id = marker.get_attribute("data-conversation-id")
    assert conv_id, "Conversation id missing on history-loaded marker"

    _send_message(page, USER_MESSAGE)
    _wait_for_assistant_reply(page)

    page.reload()
    _wait_for_history_loaded(page)

    page.locator(f"{HISTORY_MARKER}[data-conversation-id='{conv_id}']").wait_for(
        state="attached", timeout=10_000
    )
    user_messages = page.locator(f"{CHAT_MESSAGE}:has({USER_AVATAR})")
    expect(user_messages.first).to_contain_text("subscription SaaS", timeout=10_000)


def test_db_down_banner(streamlit_server: str, page: Page) -> None:
    env = _e2e_env()
    try:
        subprocess.run(  # noqa: S603, S607
            ["make", "db-down"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
            cwd=PROJECT_ROOT,
            env=env,
        )
        time.sleep(2)

        page.goto(streamlit_server)
        expect(page.get_by_text("Database is unavailable").first).to_be_visible(timeout=15_000)
    finally:
        subprocess.run(  # noqa: S603, S607
            ["make", "db-up"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
            cwd=PROJECT_ROOT,
            env=env,
        )
        time.sleep(3)
        subprocess.run(  # noqa: S603, S607
            ["make", "migrate"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
            cwd=PROJECT_ROOT,
            env=env,
        )
