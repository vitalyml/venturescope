from types import SimpleNamespace

import pytest

from venturescope.router.factory import build_router  # pyright: ignore[reportMissingImports]
from venturescope.router.fixed import FixedRouter  # pyright: ignore[reportMissingImports]
from venturescope.router.protocol import RoutingResult  # pyright: ignore[reportMissingImports]
from venturescope.router.stub import StubRouter  # pyright: ignore[reportMissingImports]


def test_stub_router_returns_generic_profile() -> None:
    result = StubRouter().classify("any idea")

    assert result.profile_name == "generic"
    assert result.confidence == 0.0
    assert result.rationale == "router not implemented yet"
    assert result.raw == {}


def test_fixed_router_returns_requested_profile() -> None:
    result = FixedRouter("subscription_recurring").classify("any idea")

    assert result.profile_name == "subscription_recurring"
    assert result.confidence == 1.0
    assert result.rationale == "fixed router selected subscription_recurring"
    assert result.raw["name"] == "subscription_recurring"


@pytest.mark.parametrize(
    ("router_spec", "expected_type"),
    [("stub", StubRouter), ("fixed:subscription_recurring", FixedRouter)],
)
def test_build_router_accepts_supported_specs(router_spec: str, expected_type: type) -> None:
    router = build_router(SimpleNamespace(router_spec=router_spec))

    assert isinstance(router, expected_type)


def test_router_protocol_is_classify_based() -> None:
    assert isinstance(StubRouter().classify("idea"), RoutingResult)


def test_build_router_rejects_unknown_profile() -> None:
    with pytest.raises(FileNotFoundError) as exc_info:
        build_router(SimpleNamespace(router_spec="fixed:unknown_xyz"))

    assert "unknown_xyz" in str(exc_info.value)
