from types import SimpleNamespace

from venturescope.conversation.router_adapter import (
    RouterAdapterSession,
    RoutingResult,
    build_router,
)


def test_fake_router_client_asks_confirmation_before_result() -> None:
    router = build_router(SimpleNamespace(fake_router_client=True, router_spec="agentic"))

    turn = router.advance("I run a subscription SaaS with monthly billing", None)

    assert turn.routing_result is None
    assert turn.question_text is not None
    assert "subscription" in turn.question_text.lower() or "recurring" in turn.question_text.lower()
    assert "Yes" in turn.question_options[0]
    assert turn.session_payload is not None


def test_fake_router_client_asks_confirmation_with_question_text() -> None:
    router = build_router(SimpleNamespace(fake_router_client=True, router_spec="agentic"))

    turn = router.advance("I run a subscription SaaS with monthly billing", None)

    assert turn.routing_result is None
    assert isinstance(turn.session_payload, RouterAdapterSession)
    assert turn.session_payload.awaiting_confirmation is True
    assert turn.session_payload.profile_name == "subscription_recurring"
    assert turn.question_text is not None
    assert "subscription" in turn.question_text.lower() or "recurring" in turn.question_text.lower()


def test_fake_router_client_confirms_profile_on_yes() -> None:
    router = build_router(SimpleNamespace(fake_router_client=True, router_spec="agentic"))

    turn = router.advance("I run a subscription SaaS with monthly billing", None)
    confirmed = router.advance("Yes, use this profile", turn.session_payload)

    assert isinstance(confirmed.routing_result, RoutingResult)
    assert confirmed.routing_result.profile_name == "subscription_recurring"
    assert confirmed.routing_result.confidence == 0.8
    assert confirmed.question_text is None
    assert confirmed.session_payload is None


def test_fake_router_client_restarts_on_no() -> None:
    router = build_router(SimpleNamespace(fake_router_client=True, router_spec="agentic"))

    turn = router.advance("I run a subscription SaaS with monthly billing", None)
    rejected = router.advance("No, choose another profile", turn.session_payload)

    assert rejected.routing_result is None
    assert rejected.question_text is not None
    assert "describe" in rejected.question_text.lower()
    assert rejected.session_payload is None


def test_fake_router_client_reasks_on_ambiguous_answer() -> None:
    router = build_router(SimpleNamespace(fake_router_client=True, router_spec="agentic"))

    turn = router.advance("I run a subscription SaaS with monthly billing", None)
    reask = router.advance("hmm, not sure", turn.session_payload)

    assert reask.routing_result is None
    assert reask.question_text is not None
    question_text = reask.question_text.lower()
    assert "subscription" in question_text or "recurring" in question_text
    assert reask.session_payload == turn.session_payload
