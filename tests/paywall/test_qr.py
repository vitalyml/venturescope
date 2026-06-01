from __future__ import annotations

from venturescope.paywall.qr import render_qr_png


def test_render_qr_png_returns_png_bytes() -> None:
    payload = "solana:Recipient1111111111111111111111111111111111111?amount=0.01"

    png = render_qr_png(payload)

    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 0


def test_render_qr_png_is_deterministic_for_same_input() -> None:
    payload = "solana:Recipient1111111111111111111111111111111111111?amount=0.01"

    first = render_qr_png(payload)
    second = render_qr_png(payload)

    assert first == second
