from types import SimpleNamespace

from venturescope.conversation.router_adapter import RoutingResult, build_router


def test_fake_router_client_returns_schema_router_result() -> None:
    router = build_router(SimpleNamespace(fake_router_client=True))

    turn = router.advance("I run a subscription SaaS with monthly billing", None)

    assert isinstance(turn.routing_result, RoutingResult)
    assert turn.routing_result.profile_name == "subscription_recurring"
    assert turn.routing_result.confidence == 0.8
    assert turn.question_text is None
    assert turn.session_payload is None
