"""Prompt-based evidence extraction for router protocol gates."""

from __future__ import annotations

from pydantic import BaseModel, Field

from venturescope.llm.client import LLMClient
from venturescope.router.models import RouterSession


class RevenueEvidence(BaseModel):
    product_known: bool
    monetization_known: bool
    user_says_monetization_unknown: bool
    user_says_no_monetization: bool
    user_wants_to_stop: bool
    missing_fields: list[str] = Field(default_factory=list)


def build_user_context(session: RouterSession) -> str:
    """Collect only user-authored text from the router session."""
    seen: set[str] = set()
    parts = []
    for text in [
        session.initial_idea,
        *(turn.content for turn in session.dialogue if turn.role == "user"),
    ]:
        stripped = text.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            parts.append(stripped)
    return "\n".join(parts)


def extract_revenue_evidence(
    session: RouterSession,
    client: LLMClient | None = None,
) -> RevenueEvidence:
    context = build_user_context(session)
    if client is None:
        return RevenueEvidence(
            product_known=bool(context.strip()),
            monetization_known=False,
            user_says_monetization_unknown=False,
            user_says_no_monetization=False,
            user_wants_to_stop=False,
            missing_fields=["monetization"],
        )

    return client.structured(
        _EVIDENCE_SYSTEM_PROMPT,
        context or "(empty)",
        RevenueEvidence,
        temperature=0.0,
    )


_EVIDENCE_SYSTEM_PROMPT = """You extract router gating evidence from user-authored text only.

Decide whether the user has explicitly provided:
- what the product/service is;
- how the business earns money;
- whether monetization is unknown/not decided;
- whether there is no monetization/no revenue/internal-only use;
- whether the user wants to stop.

Rules:
- Product description alone is not monetization evidence.
- Product category alone is not monetization evidence.
- Do not infer subscription, SaaS, marketplace, ads, retail, or contracts from product type.
- monetization_known is true only when the user explicitly states payment, pricing,
  sales, commission, subscription, usage billing, ads/sponsorship, contract/project
  payment, or another concrete revenue mechanic.
- user_says_monetization_unknown is true when the user says the revenue scheme is
  unknown, not decided, not defined, or unclear.
- user_says_no_monetization is true when the user says there is no monetization,
  no revenue, or this is internal/no-revenue use.
- If monetization_known is false and user_says_no_monetization is false,
  missing_fields must include "monetization".
- Use only these missing_fields values when needed: product, customer,
  monetization, pricing, ownership.

Return only the structured RevenueEvidence object."""
