from __future__ import annotations

from decimal import Decimal
from urllib.parse import parse_qs, urlsplit

import pytest

from venturescope.paywall import USDC_DEVNET_MINT
from venturescope.paywall.solana_pay import build_solana_pay_transfer_uri


def test_builds_uri_with_expected_fields() -> None:
    uri = build_solana_pay_transfer_uri(
        "Recipient1111111111111111111111111111111111111",
        Decimal("0.01"),
        "Reference1111111111111111111111111111111111111",
        label="VentureScope",
        message="Unlock calculator charts",
    )

    parts = urlsplit(uri)
    params = parse_qs(parts.query)

    assert parts.scheme == "solana"
    assert parts.path == "Recipient1111111111111111111111111111111111111"
    assert params == {
        "amount": ["0.01"],
        "spl-token": [USDC_DEVNET_MINT],
        "reference": ["Reference1111111111111111111111111111111111111"],
        "label": ["VentureScope"],
        "message": ["Unlock calculator charts"],
    }


def test_url_encodes_special_characters() -> None:
    uri = build_solana_pay_transfer_uri(
        "Recipient1111111111111111111111111111111111111",
        Decimal("1"),
        "Reference1111111111111111111111111111111111111",
        label="Venture Scope / Paywall",
        message="A&B + C?",
        memo="note=alpha beta",
    )

    query = urlsplit(uri).query

    assert "Venture%20Scope%20%2F%20Paywall" in query
    assert "A%26B%20%2B%20C%3F" in query
    assert "note%3Dalpha%20beta" in query


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (Decimal("0.01"), "0.01"),
        (Decimal("1"), "1"),
        (Decimal("10.000000"), "10"),
    ],
)
def test_amount_formatting(amount: Decimal, expected: str) -> None:
    uri = build_solana_pay_transfer_uri(
        "Recipient1111111111111111111111111111111111111",
        amount,
        "Reference1111111111111111111111111111111111111",
        label="VentureScope",
        message="Unlock calculator charts",
    )

    assert parse_qs(urlsplit(uri).query)["amount"] == [expected]


def test_memo_is_omitted_when_none() -> None:
    uri = build_solana_pay_transfer_uri(
        "Recipient1111111111111111111111111111111111111",
        Decimal("0.01"),
        "Reference1111111111111111111111111111111111111",
        label="VentureScope",
        message="Unlock calculator charts",
        memo=None,
    )

    assert "memo=" not in urlsplit(uri).query
