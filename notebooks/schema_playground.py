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
# # Schema Playground
#
# Minimal smoke tests for routing and populating `BusinessSchema` from a free-text business idea.

# %%
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from openai.lib._parsing._responses import type_to_text_format_param
from pydantic import BaseModel, field_validator

project_root = next(
    base for base in [Path.cwd(), *Path.cwd().parents] if (base / "src/venturescope").exists()
)
src_path = str(project_root / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from venturescope.schema.business import BusinessSchema  # noqa: E402

load_dotenv(project_root / ".env")

# %%
client = OpenAI()
fmt = type_to_text_format_param(BusinessSchema)


def scrub(schema):
    if isinstance(schema, dict):
        for key in ("default", "title", "minItems", "maxItems"):
            schema.pop(key, None)
        if "prefixItems" in schema:
            schema["items"] = schema.pop("prefixItems")[0]
        for value in schema.values():
            scrub(value)
    elif isinstance(schema, list):
        for value in schema:
            scrub(value)


scrub(fmt["schema"])
instructions = (
    "Extract only; do not estimate. Fill categorical fields that are directly "
    "implied by the idea. Every unknown numeric, region, currency, cost, growth, "
    "retention, runway, team, and tax parameter must be MISSING/null. Always "
    "include exactly one revenue_streams item."
)

business_idea = "B2B SaaS for marketing analytics"
response = client.responses.create(
    model="gpt-4o-mini",
    input=[
        {"role": "system", "content": instructions},
        {"role": "user", "content": business_idea},
    ],
    text={"format": fmt},
    temperature=0.1,
)
schema = BusinessSchema.model_validate_json(response.output_text)

# %%
print(schema.model_dump_json(indent=2))

# %%
profile_dir = project_root / "src/venturescope/schema/profiles"
profiles = [
    {k: data[k] for k in ("name", "display_name", "description")}
    for data in (json.loads(path.read_text()) for path in sorted(profile_dir.glob("*.json")))
]
profile_context = "\n".join(
    f"- {p['name']} ({p['display_name']}): {p['description']}" for p in profiles
)
profiles

# %%
profile_names = [p["name"] for p in profiles]
router_format = {
    "type": "json_schema",
    "name": "RouterResult",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "profile_name": {"type": "string", "enum": profile_names},
            "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
        },
        "required": ["profile_name", "confidence"],
        "additionalProperties": False,
    },
}


class RouterResult(BaseModel):
    profile_name: str
    confidence: int

    @field_validator("profile_name")
    @classmethod
    def known_profile(cls, value):
        if value not in profile_names:
            raise ValueError(f"unknown profile: {value}")
        return value

    @field_validator("confidence")
    @classmethod
    def valid_confidence(cls, value):
        if not 0 <= value <= 100:
            raise ValueError(f"invalid confidence: {value}")
        return value


# %%
router_prompt = (
    "Classify by main revenue, ignoring industry/product/tech wording. "
    "Pick one profile_name: marketplace_platform=buyer/seller commission; "
    "subscription_recurring=recurring access fees; "
    "project_contract=bespoke or service contracts; "
    "unit_production=produced goods per-unit/wholesale; "
    "transactional_retail=one-off own goods/services; "
    "generic=unclear/free/mixed/no fit. "
    "Return profile_name and confidence 0-100. Profiles:\n"
    f"{profile_context}"
)


def route_idea(idea):
    response = client.responses.create(
        model="gpt-4o-mini",
        input=[
            {"role": "system", "content": router_prompt},
            {"role": "user", "content": idea},
        ],
        text={"format": router_format},
        temperature=0.1,
    )
    return RouterResult.model_validate_json(response.output_text)


route_idea(business_idea)

# %%
test_ideas = [
    ("B2B SaaS for marketing analytics", "subscription_recurring"),
    ("Neighborhood coffee shop selling drinks and pastries", "transactional_retail"),
    ("Marketplace connecting homeowners with vetted plumbers", "marketplace_platform"),
    ("Custom software agency building enterprise internal tools", "project_contract"),
    ("Small factory producing reusable water bottles wholesale", "unit_production"),
    ("Online course platform with one-time payment per course", "transactional_retail"),
    ("Monthly subscription box of artisan coffee beans", "subscription_recurring"),
    ("Meal kit delivery service with weekly subscription", "subscription_recurring"),
    ("Standalone mobile game with in-app purchases, no subscription", "transactional_retail"),
    ("Food delivery app that takes commission from restaurants", "marketplace_platform"),
    ("Dark kitchen that cooks and delivers its own meals", "transactional_retail"),
    ("Freelance platform connecting writers with small businesses", "marketplace_platform"),
    ("Boutique PR agency serving 5 enterprise clients per year", "project_contract"),
    ("Craft brewery selling bottled beer to supermarkets", "unit_production"),
    ("Bakery selling bread directly to walk-in customers", "transactional_retail"),
    ("Contract manufacturer producing electronics for other brands", "unit_production"),
    ("Software agency that also sells a SaaS productivity tool", "project_contract"),
    ("Gym with monthly memberships and a retail store for supplements", "subscription_recurring"),
    ("Consulting firm with a proprietary SaaS analytics platform", "project_contract"),
    ("Restaurant chain with a loyalty subscription program", "transactional_retail"),
    ("Urban farm growing mushrooms for local restaurants", "generic"),
    ("Mobile app for tracking personal habits, free to use", "generic"),
    ("Non-profit running free coding bootcamps for teenagers", "generic"),
    ("Art gallery that also rents space for private events", "generic"),
    ("SaaS-powered logistics company with owned trucks and drivers", "project_contract"),
    ("Platform-as-a-service for building internal dashboards", "subscription_recurring"),
    ("Subscription service for luxury handbag rentals", "subscription_recurring"),
    ("AI startup selling custom models to three enterprise clients", "project_contract"),
]

correct = 0
print(f"{'Idea':<68} {'Expected':<24} {'Actual':<24} {'Conf':<6} OK")
print("-" * 128)
for idea, expected in test_ideas:
    result = route_idea(idea)
    actual = result.profile_name
    ok = actual == expected
    correct += ok
    print(f"{idea[:66]:<68} {expected:<24} {actual:<24} {result.confidence:>3}%   {ok}")

print(f"\nAccuracy: {correct}/{len(test_ideas)} = {correct / len(test_ideas):.0%}")

# %%
