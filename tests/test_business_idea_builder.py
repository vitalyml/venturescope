"""Unit tests for ``_build_business_idea``.

Locks down the fix for the search-query pollution bug: the description must
contain only the original idea pitch, not the concatenation of every user
message in the conversation (which previously leaked router answers like
"Yes, use this profile" verbatim into Google search queries).
"""

from __future__ import annotations

from uuid import uuid4

from venturescope.conversation.graph import _build_business_idea
from venturescope.conversation.state import ConversationState, Msg


def test_description_uses_first_user_message_only() -> None:
    state = ConversationState(
        conversation_id=uuid4(),
        messages=[
            Msg(role="user", content="Monthly coffee delivery for office teams", seq=1),
            Msg(role="assistant", content="Where is this based?", seq=2),
            Msg(role="user", content="serbia", seq=3),
            Msg(role="assistant", content="Currency?", seq=4),
            Msg(role="user", content="EUR", seq=5),
        ],
        last_user_message="Yes, use this profile",
    )
    idea = _build_business_idea(state)
    assert idea.description == "Monthly coffee delivery for office teams"
    # Critically, none of the router answers leak in
    assert "serbia" not in idea.description
    assert "EUR" not in idea.description
    assert "Yes, use this profile" not in idea.description
    # And no newlines
    assert "\n" not in idea.description


def test_description_falls_back_to_last_user_message_when_history_empty() -> None:
    state = ConversationState(
        conversation_id=uuid4(),
        messages=[],
        last_user_message="A SaaS for plumbers",
    )
    idea = _build_business_idea(state)
    assert idea.description == "A SaaS for plumbers"


def test_description_uses_sentinel_when_nothing_available() -> None:
    state = ConversationState(
        conversation_id=uuid4(),
        messages=[],
        last_user_message=None,
    )
    idea = _build_business_idea(state)
    assert idea.description == "(no description provided)"


def test_description_skips_assistant_messages_to_find_first_user_message() -> None:
    state = ConversationState(
        conversation_id=uuid4(),
        messages=[
            Msg(role="assistant", content="Hello, what's your idea?", seq=1),
            Msg(role="user", content="A car rental marketplace", seq=2),
            Msg(role="user", content="any country", seq=3),
        ],
    )
    idea = _build_business_idea(state)
    assert idea.description == "A car rental marketplace"


def test_description_is_stripped() -> None:
    state = ConversationState(
        conversation_id=uuid4(),
        messages=[Msg(role="user", content="  \n  pitch with whitespace \n", seq=1)],
    )
    idea = _build_business_idea(state)
    assert idea.description == "pitch with whitespace"
