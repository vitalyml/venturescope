"""CLI entry point: create ``langgraph`` schema and run PostgresSaver setup."""

from __future__ import annotations

import sys

from venturescope.config import get_settings
from venturescope.conversation.checkpointer import (
    build_checkpointer_pool,
    setup_checkpointer,
)
from venturescope.observability.logging import configure_logging


def main() -> int:
    settings = get_settings()
    configure_logging(settings)
    pool = build_checkpointer_pool(settings)
    try:
        setup_checkpointer(pool, settings.langgraph_schema)
    except Exception as exc:
        print(f"Checkpointer setup failed: {exc}", file=sys.stderr)
        return 1
    finally:
        pool.close()

    print(f"Checkpointer setup complete in schema '{settings.langgraph_schema}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
