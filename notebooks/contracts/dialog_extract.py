# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python (venturescope)
#     language: python
#     name: venturescope
# ---

# %% [markdown]
# # Extract One Dialog As `BusinessDocument`
#
# Short notebook for inspecting one conversation from dev Postgres. It shows raw messages and validates the latest `schema_snapshots.business_schema` JSON through `venturescope.contracts.BusinessDocument`.

# %%
from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv
from IPython.display import JSON, Markdown, display
from psycopg import connect
from psycopg.rows import dict_row

project_root = Path.cwd()
if not (project_root / "src").exists():
    project_root = project_root.parent

src_path = str(project_root / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

load_dotenv(project_root / ".env")

from venturescope.config import get_settings
from venturescope.contracts import BusinessDocument

# %%
# Set a concrete id to inspect a specific dialog, or keep None for latest.
CONVERSATION_ID: str | None = None


def to_libpq_dsn(database_url: str) -> str:
    prefix = "postgresql+psycopg://"
    if database_url.startswith(prefix):
        return "postgresql://" + database_url[len(prefix) :]
    return database_url


settings = get_settings()
dsn = to_libpq_dsn(settings.database_url)
dsn

# %%
import pandas as pd
from IPython.display import display, Markdown

with connect(dsn, row_factory=dict_row) as conn:
    conversations = conn.execute(
        """
        select id::text,
               title,
               status,
               detected_profile,
               detected_profile_confidence,
               created_at::text,
               updated_at::text
        from public.conversations
        order by created_at desc
        limit 30
        """
    ).fetchall()

conversations_df = pd.DataFrame(conversations)

display(Markdown("## Conversations"))
display(conversations_df)

# %%
CONVERSATION_ID = "85f67847-4a5e-46bf-a73d-1f35126f7c9f"

# %%
with connect(dsn, row_factory=dict_row) as conn:
    conversation = conn.execute(
        """
        select id::text,
               title,
               status,
               detected_profile,
               detected_profile_confidence,
               created_at::text,
               updated_at::text
        from public.conversations
        where id = %s
        """,
        (CONVERSATION_ID,),
    ).fetchone()

    if conversation is None:
        raise RuntimeError(f"Conversation not found: {CONVERSATION_ID}")

    messages = conn.execute(
        """
        select seq,
               role,
               content,
               turn_status,
               created_at::text,
               meta
        from public.messages
        where conversation_id = %s
        order by seq
        """,
        (CONVERSATION_ID,),
    ).fetchall()

    snapshots = conn.execute(
        """
        select id::text,
               message_id::text,
               created_at::text,
               business_schema
        from public.schema_snapshots
        where conversation_id = %s
        order by created_at
        """,
        (CONVERSATION_ID,),
    ).fetchall()


display(
    Markdown(
        "\n".join(
            [
                f"## Conversation `{conversation['id']}`",
                f"- title: `{conversation['title']}`",
                f"- status: `{conversation['status']}`",
                f"- detected_profile: `{conversation['detected_profile']}`",
                f"- confidence: `{conversation['detected_profile_confidence']}`",
                f"- created_at: `{conversation['created_at']}`",
                f"- updated_at: `{conversation['updated_at']}`",
                f"- messages: `{len(messages)}`",
                f"- snapshots: `{len(snapshots)}`",
            ]
        )
    )
)

messages_df = pd.DataFrame(messages)

display(Markdown("## Messages"))
display(messages_df[["seq", "role", "turn_status", "created_at", "content"]])

snapshots_df = pd.DataFrame(snapshots)

display(Markdown("## Schema snapshots"))

# %%
import pandas as pd
from IPython.display import display, Markdown, JSON


def flatten_dict(d, prefix=""):
    rows = []

    for key, value in d.items():
        path = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            rows.extend(flatten_dict(value, path))
        elif isinstance(value, list):
            rows.append({
                "field": path,
                "value": value,
                "filled": bool(value),
            })
        else:
            rows.append({
                "field": path,
                "value": value,
                "filled": value not in [None, "", [], {}],
            })

    return rows


if not snapshots:
    display(Markdown("No `schema_snapshots` found for this conversation."))
else:
    latest_snapshot = snapshots[-1]
    document = BusinessDocument.model_validate(latest_snapshot["business_schema"])

    data = document.model_dump(mode="json")

    # 1. Краткая сводка
    summary_df = pd.DataFrame([
        ["snapshot_id", latest_snapshot["id"]],
        ["snapshot_created_at", latest_snapshot["created_at"]],
        ["message_id", latest_snapshot["message_id"]],
        ["active_profile_name", document.active_profile_name],
        ["domain_profile_name", document.domain_profile_name],
        ["schema_revision", document.schema_revision],
        ["input_revision", document.input_revision],
        ["completeness", f"{document.completeness():.2%}"],
    ], columns=["field", "value"])

    display(Markdown("## Latest BusinessDocument snapshot"))
    display(summary_df)

    # 2. Все поля плоской таблицей
    fields_df = pd.DataFrame(flatten_dict(data))

    fields_df["status"] = fields_df["filled"].map({
        True: "filled",
        False: "missing",
    })

    fields_df = fields_df[["status", "field", "value"]]

    display(Markdown("## Fields"))
    display(fields_df)

    # 3. Отдельно незаполненные поля
    missing_df = fields_df[fields_df["status"] == "missing"]

    display(Markdown("## Missing fields"))
    display(missing_df)

# %%
display(summary_df)
display(fields_df[fields_df["status"] == "filled"])
display(fields_df[fields_df["status"] == "missing"])

# %%
