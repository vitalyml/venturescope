"""Шов (seam) проверки доступа к платной фиче.

Реальную проверку оплаты (крипта) подключит отдельная ветка/разработчик. Здесь —
только интерфейс, который дёргает UI. По умолчанию фича заблокирована; для
локального демо выставить ``VENTURESCOPE_LEVER_UNLOCKED=1``.

Контракт для ветки оплаты: заменить тело ``is_unlocked`` на реальную проверку
(по ``conversation_id`` / платёжному статусу), сигнатуру сохранить.
"""

from __future__ import annotations

import os


def is_unlocked(*, conversation_id: str | None = None) -> bool:
    """Разблокирована ли платная фича для данной сессии/разговора.

    ЗАГЛУШКА: читает env-флаг. Ветка с крипто-оплатой заменит реализацию.
    """
    _ = conversation_id
    return os.getenv("VENTURESCOPE_LEVER_UNLOCKED", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


__all__ = ["is_unlocked"]
