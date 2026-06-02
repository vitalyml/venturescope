"""QR helpers for the paywall."""

from __future__ import annotations

from io import BytesIO

import qrcode
from qrcode.constants import ERROR_CORRECT_M
from qrcode.image.pil import PilImage


def render_qr_png(payload: str) -> bytes:
    """Render a QR code as PNG bytes."""

    qr = qrcode.QRCode(
        version=None,
        error_correction=ERROR_CORRECT_M,
        box_size=10,
        border=4,
    )
    qr.add_data(payload)
    qr.make(fit=True)

    image = qr.make_image(image_factory=PilImage, fill_color="black", back_color="white")
    buffer = BytesIO()
    image.get_image().save(buffer, format="PNG")
    return buffer.getvalue()
