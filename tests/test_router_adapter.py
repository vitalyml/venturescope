from types import SimpleNamespace

from venturescope.conversation.manager import (
    _coerce_int_distribution,
    _extract_router_distribution,
)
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


def test_coerce_int_distribution_passes_clean_dict() -> None:
    assert _coerce_int_distribution({"a": 80, "b": 10, "c": 10}) == {"a": 80, "b": 10, "c": 10}


def test_coerce_int_distribution_accepts_numeric_strings() -> None:
    assert _coerce_int_distribution({"a": "70", "b": "30"}) == {"a": 70, "b": 30}


def test_coerce_int_distribution_rejects_empty_or_non_dict() -> None:
    assert _coerce_int_distribution(None) is None
    assert _coerce_int_distribution({}) is None
    assert _coerce_int_distribution([("a", 1)]) is None


def test_coerce_int_distribution_rejects_non_numeric_values() -> None:
    assert _coerce_int_distribution({"a": "many"}) is None


def test_extract_router_distribution_prefers_top_level_last_distribution() -> None:
    payload = {
        "last_distribution": {"subscription_recurring": 90, "marketplace_platform": 10},
        "raw": {"all_profile_probabilities": {"unit_production": 80}},
    }
    assert _extract_router_distribution(payload) == {
        "subscription_recurring": 90,
        "marketplace_platform": 10,
    }


def test_extract_router_distribution_falls_back_to_raw_during_confirmation() -> None:
    payload = {
        "raw": {"all_profile_probabilities": {"subscription_recurring": 85, "project_contract": 15}}
    }
    assert _extract_router_distribution(payload) == {
        "subscription_recurring": 85,
        "project_contract": 15,
    }


def test_extract_router_distribution_returns_none_when_nothing_available() -> None:
    assert _extract_router_distribution({}) is None
    assert _extract_router_distribution({"last_distribution": None, "raw": {}}) is None
    assert _extract_router_distribution({"raw": {"all_profile_probabilities": {}}}) is None
