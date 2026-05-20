"""End-to-end eval cases for VentureScope's full agent pipeline.

5 cases, all routing to ``subscription_recurring``. See
``README.md`` "Pivot 2026-05-14: stated vs researched scoring" for the
scoring split. In short:

- ``stated_facts``: critical fields whose value is dictated by the case
  (price, initial units). Scored by EXACT-MATCH against the founder's
  declared number, with a per-field tolerance. No external research.
- ``expected_ranges``: critical fields the founder doesn't precisely
  know (CAC, churn, salaries). Scored against TIGHT research-grounded
  10th-90th percentile ranges. Research prompt template at the bottom
  of this file.
- ``known_facts``: founder persona for the user-simulator LLM. Free-form
  natural-language facts, used to phrase answers naturally. Includes
  rough fallbacks for researched fields (so the founder gives a number
  if pressed without prior search — needed to test the WEB-skip path).

Cases (Q4 in README.md):

| # | sketch | B2B/B2C | currency | niche depth |
|---|---|---|---|---|
| sub-01 | B2B HR analytics SaaS, $99/seat/mo, San Francisco | B2B | USD | known |
| sub-02 | B2C language-learning app, €9/mo, Berlin | B2C | EUR | known |
| sub-03 | B2B regulatory reporting for EU asset managers, €499/mo, Amsterdam | B2B | EUR | narrow |
| sub-04 | B2C niche fitness coaching subscription, $49/mo, Austin | B2C | USD | premium |
| sub-05 | B2B construction PM SaaS for UK SMEs, £79/seat/mo, Manchester | B2B | GBP | mid |

Critical params (5 per case × 5 cases = 25 scoring points):

- ``revenue_streams[0].price_per_unit`` (STATED, exact-match ±10%)
- ``revenue_streams[0].units_per_month_initial`` (STATED, exact-match ±20%)
- ``customer_dynamics.monthly_churn_rate`` (RESEARCHED, range)
- ``customer_dynamics.acquisition_cost_per_customer`` (RESEARCHED, range)
- ``core.opex_salaries_monthly`` (RESEARCHED aggregate total, range)

Total research prompts to run externally: 5 cases × 3 researched = 15.


Research prompt template (TIGHT 10th-90th percentile)
=====================================================

Copy the block below into a search-grounded LLM (ChatGPT with web
search, Perplexity, etc.) once per ``(case, researched_field)`` pair.
``format_research_request(case, target_field)`` emits the prompt
pre-filled.

------------------------------------------------------------------
You are building a TIGHT 10th-90th percentile range for ONE financial
parameter of a SPECIFIC startup idea. Your output is a single JSON
object that will be committed to a Python eval dataset.

INPUTS:
- idea: <one-line idea description>
- location: <city, country>
- reporting_currency: <ISO 4217 code>
- target_field: <BusinessSchema dotted path>
- field_human_name: <e.g. "monthly customer churn rate">
- relevant_context: <stated facts about THIS case that should anchor
                     the range — team size, segment, tier, founding
                     capital, etc.>

TASK:
1. Write a one-sentence ``metric_definition`` that pins down EXACTLY
   what is being measured (segment, scope, gross vs net, recurring
   vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and
   geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS
   specific idea (anchored on the relevant_context). NOT an industry
   envelope.
4. Pick the strongest single ``source_url`` to cite.

OUTPUT (strict JSON, no commentary):
{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}

CONSTRAINTS:
- Range MUST be in the case's reporting currency.
- TIGHT: ``preferred_range_high / preferred_range_low ≤ 3``. If you
  cannot honestly narrow below 3x with the sources you found, submit
  the tightest defensible range and add ``"low_confidence": true`` to
  ``notes`` — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team
  composition based on the case's team size and location, then range
  the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
------------------------------------------------------------------
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# --- Field categories ---------------------------------------------------

STATED_FIELDS: list[str] = [
    "revenue_streams[0].price_per_unit",
    "revenue_streams[0].units_per_month_initial",
]

RESEARCHED_FIELDS: list[str] = [
    "customer_dynamics.monthly_churn_rate",
    "customer_dynamics.acquisition_cost_per_customer",
    "core.opex_salaries_monthly",
]

CRITICAL_FIELDS: list[str] = STATED_FIELDS + RESEARCHED_FIELDS

FIELD_HUMAN_NAME: dict[str, str] = {
    "revenue_streams[0].price_per_unit": "monthly subscription price per paying customer/seat",
    "revenue_streams[0].units_per_month_initial": "paying customers/seats acquired in month 1",
    "customer_dynamics.monthly_churn_rate": "monthly customer churn rate (paying-customer cancellations / month)",
    "customer_dynamics.acquisition_cost_per_customer": "blended customer acquisition cost per paying customer",
    "core.opex_salaries_monthly": "monthly total salaries cost (gross, employer-side, all initial team)",
}

# --- Scoring models -----------------------------------------------------


class StatedFact(BaseModel):
    """Founder's declared number for a STATED critical field.

    Scoring rule: ``relative_error = abs(value - actual) / abs(value)``
    must be ≤ ``tolerance_pct / 100``. Captures "did the planner
    faithfully record what the founder said".
    """

    value: float
    unit: str
    tolerance_pct: float = Field(
        default=10.0,
        description="Allowed relative error in percent (e.g. 10.0 = ±10%)",
    )
    note: str = Field(default="", description="Where this number comes from in the case")


class ResearchRange(BaseModel):
    """Research-grounded TIGHT range for a RESEARCHED critical field."""

    metric_definition: str = Field(..., description="One-sentence exact definition")
    preferred_range_low: float
    preferred_range_high: float
    unit: str
    source_url: str = Field(default="", description="Primary supporting URL")
    supporting_urls: list[str] = Field(default_factory=list)
    notes: str = Field(default="")


class EndToEndEvalCase(BaseModel):
    """One end-to-end eval case for the full agent pipeline."""

    id: str
    idea: str = Field(..., description="One-line description fed to BusinessIdea.description")
    location: str = Field(..., description="City and country anchor")
    currency: str = Field(..., min_length=3, max_length=3, description="ISO 4217")
    target_profile: Literal["subscription_recurring"] = "subscription_recurring"

    # Persona facts the founder "knows" — natural-language strings used
    # by the simulator LLM to phrase answers. Keys are SEMANTIC, not
    # BusinessSchema paths.
    known_facts: dict[str, str] = Field(default_factory=dict)

    # STATED critical fields → exact-match scoring. Keys are
    # BusinessSchema paths.
    stated_facts: dict[str, StatedFact] = Field(default_factory=dict)

    # RESEARCHED critical fields → range scoring. Keys are
    # BusinessSchema paths. Empty until populated via the research
    # prompt template above.
    expected_ranges: dict[str, ResearchRange] = Field(default_factory=dict)

    # Per-case anchors for the research LLM (team size, segment, tier).
    # Pasted into the ``relevant_context`` slot of the research prompt
    # so the LLM produces a TIGHT range, not an industry envelope.
    research_context: str = Field(
        default="",
        description="Anchoring facts about this case for the research prompt",
    )


# --- Cases --------------------------------------------------------------

EVAL_CASES: list[EndToEndEvalCase] = [
    EndToEndEvalCase(
        id="sub-01",
        idea="B2B HR analytics SaaS for tech companies, $99/seat/month.",
        location="San Francisco, USA",
        currency="USD",
        known_facts={
            "pricing_model": "$99 per seat per month, billed monthly, no annual discount yet.",
            "target_audience": "HR teams at US-based tech companies with 200-1000 employees.",
            "units_per_month_initial": (
                "We expect roughly 30 paying seats in month 1 — about 3 customers averaging 10 seats each."
            ),
            "team_initial": "2 cofounders (CEO + CTO) + 1 senior engineer, all in San Francisco.",
            "opex_salaries_monthly_fallback": (
                "Total salaries probably around $50-60k/month for the three of us, but you should benchmark SF rates."
            ),
            "founding_capital": "$750k seed round closed last quarter.",
            "marketing_budget_monthly": "$15k/month — mostly LinkedIn ads + content marketing.",
            "launch_horizon_months": "Launching in about 4 months — currently in private beta.",
            "monthly_churn_rate_fallback": (
                "We hope around 3% monthly but we have no real data yet — that's why we're asking for benchmarks."
            ),
            "acquisition_cost_per_customer_fallback": (
                "Honestly no idea — that's exactly what we want to find out from industry data."
            ),
            "tax_rate": "21% US federal corporate rate, ignore state for now.",
            "language_preference": "English",
        },
        stated_facts={
            "revenue_streams[0].price_per_unit": StatedFact(
                value=99.0,
                unit="USD/seat/month",
                tolerance_pct=10.0,
                note="Stated in idea: '$99/seat/month'.",
            ),
            "revenue_streams[0].units_per_month_initial": StatedFact(
                value=30.0,
                unit="paying seats/month",
                tolerance_pct=20.0,
                note="Founder projection in known_facts: '~30 paying seats in month 1'.",
            ),
        },
        research_context=(
            "B2B SaaS sold to HR teams at US tech companies (200-1000 employees). "
            "Initial team: 2 cofounders (CEO+CTO) + 1 senior engineer in San Francisco. "
            "Founding capital $750k seed. Marketing budget $15k/month."
        ),
        expected_ranges={
            "customer_dynamics.monthly_churn_rate": ResearchRange(
                metric_definition=(
                    "Monthly gross customer/logo churn rate for the B2B HR analytics SaaS, "
                    "measured as paying company accounts in the US 200-1000-employee tech-company "
                    "segment that cancel or fail to renew during a calendar month divided by "
                    "paying company accounts active at the start of that month, excluding seat "
                    "downgrades, expansion/contraction, trials, and recovered billing failures."
                ),
                preferred_range_low=0.012,
                preferred_range_high=0.035,
                unit="rate/month",
                source_url="https://recurly.com/research/churn-rate-benchmarks/",
                supporting_urls=[
                    "https://www.saas-capital.com/wp-content/uploads/2023/05/RB28WS1-2023-B2B-SaaS-Retention-Benchmarks.pdf",
                    "https://chartmogul.com/reports/saas-retention-the-new-normal/",
                    "https://www.vitally.io/post/saas-churn-benchmarks",
                ],
                notes=(
                    "Logo churn at the paying-company level, not seat-level or revenue churn. "
                    "$99/seat/month implies low-to-mid ACV for HR teams, likely below enterprise-contract "
                    "stickiness, while the 200-1000 employee tech-company ICP should churn less than "
                    "SMB/self-serve SaaS; early seed-stage execution risk pushes the plausible range "
                    "above mature mid-market SaaS best-in-class levels. tight ratio = 2.92x."
                ),
            ),
            "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
                metric_definition=(
                    "Blended customer acquisition cost per new paying company account for a US B2B "
                    "HR analytics SaaS selling to 200-1000-employee tech-company HR teams, calculated "
                    "over a rolling quarter as total cash sales-and-marketing acquisition spend "
                    "divided by new paying customer logos acquired, excluding trials, free users, "
                    "onboarding/implementation costs, customer success, support, R&D, and "
                    "retention/expansion spend."
                ),
                preferred_range_low=3000.0,
                preferred_range_high=9000.0,
                unit="USD per new paying customer account",
                source_url="https://firstpagesage.com/marketing/average-cac-for-saas-businesses-by-industry-and-customer-type-fc/",
                supporting_urls=[
                    "https://www.benchmarkit.ai/2024benchmarks",
                    "https://stripe.com/resources/more/cac-in-saas",
                ],
                notes=(
                    "Sales-assisted, founder-led mid-market acquisition, not self-serve seat-level CAC. "
                    "The 200-1000 employee ICP sits between middle-market and light enterprise HR SaaS; "
                    "the $15k/month marketing budget and lack of dedicated sales headcount keep cash "
                    "CAC below mature enterprise sales-led levels, while San Francisco tech-company "
                    "targeting and multi-stakeholder HR buying push it above SMB HR SaaS benchmarks. "
                    "tight ratio = 3.0x (at constraint boundary)."
                ),
            ),
            "core.opex_salaries_monthly": ResearchRange(
                metric_definition=(
                    "Monthly gross employer-side salary cost for the initial San Francisco team of "
                    "2 full-time cofounders (CEO and CTO) plus 1 full-time senior engineer, measured "
                    "as recurring cash base payroll plus required employer payroll taxes, excluding "
                    "equity, bonuses, commissions, optional benefits, recruiting fees, contractors, "
                    "software, office costs, and marketing."
                ),
                preferred_range_low=29000.0,
                preferred_range_high=46000.0,
                unit="USD/month",
                source_url="https://kruzeconsulting.com/blog/startup-ceo-salary-report/",
                supporting_urls=[
                    "https://kruzeconsulting.com/blog/startup-compensation-guide/",
                    "https://www.salary.com/research/salary/alternate/senior-software-engineer-salary/san-francisco-ca",
                    "https://www.startupcfo.ai/insights/startup-founder-salary-report-2026",
                ],
                notes=(
                    "Seed/pre-seed founder cash salaries around $90k-$140k each ($750k seed capital "
                    "constraint), plus one SF senior engineer at $140k-$190k base; employer-side "
                    "payroll burden ~10% for required payroll taxes and statutory costs, not full "
                    "benefits-loaded compensation. Founder's fallback ($50-60k/mo in known_facts) is "
                    "ABOVE this range — intentional tension testing whether planner decomposes per "
                    "role and searches SF salaries vs trusting founder's gut. tight ratio = 1.59x."
                ),
            ),
        },
    ),
    EndToEndEvalCase(
        id="sub-02",
        idea="B2C language-learning mobile app for working professionals in Berlin, €9/month.",
        location="Berlin, Germany",
        currency="EUR",
        known_facts={
            "pricing_model": "€9 per month, billed monthly, single tier.",
            "target_audience": (
                "Berlin-based working professionals (25-45) learning German or business English; mobile-first."
            ),
            "units_per_month_initial": (
                "We project around 500 paying subs in month 1 after a 3-month free beta."
            ),
            "team_initial": "1 founder + 1 mobile developer, both in Berlin.",
            "opex_salaries_monthly_fallback": (
                "About €11-14k/month for the two of us, but please use Berlin tech-salary benchmarks."
            ),
            "founding_capital": "€200k friends-and-family round.",
            "marketing_budget_monthly": "€8k/month, mostly paid social (Instagram + TikTok).",
            "launch_horizon_months": "Already in private beta, public launch in 2 months.",
            "monthly_churn_rate_fallback": (
                "Consumer apps have high churn — maybe 8-12%? We don't have first-party data."
            ),
            "acquisition_cost_per_customer_fallback": (
                "Cost per app install is around €3, but conversion to paid is unclear — please benchmark."
            ),
            "tax_rate": "Germany corporate tax ~30% combined, but ignore for V1.",
            "language_preference": "English",
        },
        stated_facts={
            "revenue_streams[0].price_per_unit": StatedFact(
                value=9.0,
                unit="EUR/subscriber/month",
                tolerance_pct=10.0,
                note="Stated in idea: '€9/month'.",
            ),
            "revenue_streams[0].units_per_month_initial": StatedFact(
                value=500.0,
                unit="paying subscribers/month",
                tolerance_pct=20.0,
                note="Founder projection: '~500 paying subs in month 1'.",
            ),
        },
        research_context=(
            "B2C language-learning mobile subscription app, €9/mo single tier. "
            "Target: Berlin working professionals 25-45. Team: 1 founder + 1 mobile dev "
            "in Berlin. Founding capital €200k F&F. Marketing €8k/mo paid social."
        ),
        expected_ranges={
            "customer_dynamics.monthly_churn_rate": ResearchRange(
                metric_definition=(
                    "Monthly gross paying-subscriber churn rate for the Berlin B2C language-learning "
                    "mobile app, measured as individual paid €9/month subscribers in the 25-45 "
                    "working-professional target segment who cancel or whose subscription expires "
                    "during a calendar month divided by paid subscribers active at the start of that "
                    "month, excluding free users, trials that never convert, reactivations, refunds "
                    "after the churn month, and plan changes."
                ),
                preferred_range_low=0.07,
                preferred_range_high=0.15,
                unit="rate/month",
                source_url="https://www.revenuecat.com/state-of-subscription-apps-2025/",
                supporting_urls=[
                    "https://recurly.com/blog/state-of-subscriptions-report-chapter-breakout/",
                    "https://adapty.io/blog/education-app-subscription-benchmarks/",
                    "https://www.businessofapps.com/data/education-app-benchmarks/",
                ],
                notes=(
                    "App-store/mobile paid subscription churn rather than install-base retention. "
                    "€9/month single-tier education app acquired mostly through paid social should "
                    "churn materially above broad consumer-subscription averages, but below casual "
                    "weekly-plan apps; Berlin working professionals may have stronger language-learning "
                    "intent, while the small early team and limited product depth increase churn risk. "
                    "tight ratio = 2.14x."
                ),
            ),
            "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
                metric_definition=(
                    "Blended customer acquisition cost per new paying subscriber for the Berlin B2C "
                    "language-learning mobile app, calculated over a rolling month as total "
                    "acquisition spend for paid social/app-install campaigns plus directly "
                    "attributable creative, attribution, and marketing tooling costs divided by new "
                    "individual €9/month paying subscribers acquired in that month, excluding free "
                    "users, unpaid trials that do not convert, refunds, organic-only brand traffic "
                    "not driven by the campaign, and retention or reactivation spend."
                ),
                preferred_range_low=45.0,
                preferred_range_high=125.0,
                unit="EUR per new paying subscriber",
                source_url="https://www.adaction.com/blog/mobile-app-user-acquisition-cost",
                supporting_urls=[
                    "https://adapty.io/blog/education-app-subscription-benchmarks/",
                    "https://www.revenuecat.com/state-of-subscription-apps-2025/",
                    "https://www.businessofapps.com/ads/cpi/research/cost-per-install/",
                ],
                notes=(
                    "Mostly paid-social acquisition in Germany/Berlin with limited organic brand lift, "
                    "using education-app install-to-trial and trial-to-paid conversion benchmarks to "
                    "translate CPI/CPA into paying-subscriber CAC. €9/month price and early-stage "
                    "product cap sustainable bids, while Berlin working-professional targeting and "
                    "language-learning competition keep CAC materially above broad consumer app "
                    "install costs. tight ratio = 2.78x."
                ),
            ),
            "core.opex_salaries_monthly": ResearchRange(
                metric_definition=(
                    "Monthly gross employer-side salary cost for the Berlin initial team of 1 "
                    "full-time founder and 1 full-time mobile developer, measured as recurring cash "
                    "base payroll plus mandatory German employer social-security/payroll contributions, "
                    "excluding equity, bonuses, dividends, contractors, recruiting fees, optional "
                    "benefits, equipment, office costs, software, and marketing spend."
                ),
                preferred_range_low=8500.0,
                preferred_range_high=14500.0,
                unit="EUR/month",
                source_url="https://handpickedberlin.com/how-much-do-berlin-founders-pay-themselves/",
                supporting_urls=[
                    "https://germantechjobs.de/en/salaries/Mobile/Berlin/all",
                    "https://taxsummaries.pwc.com/germany/individual/other-taxes",
                    "https://fmcgroup.com/employment-cost-germany/",
                ],
                notes=(
                    "Lean pre-seed/F&F-funded founder salary of ~€30-60k/year (€200k capital and "
                    "€8k/month marketing leave limited runway), plus Berlin mobile developer at "
                    "~€50-80k/year; employer-side German payroll burden ~20-23% on top of gross "
                    "salary, no bonus or benefits loading. Founder's fallback (€11-14k/mo) is "
                    "ABOVE-CENTER but within range — realistic. tight ratio = 1.71x."
                ),
            ),
        },
    ),
    EndToEndEvalCase(
        id="sub-03",
        idea="B2B regulatory reporting SaaS for small/mid EU asset managers, €499/month per firm.",
        location="Amsterdam, Netherlands",
        currency="EUR",
        known_facts={
            "pricing_model": "€499/month per asset-management firm, flat fee — no per-seat tier.",
            "target_audience": (
                "Small and mid-sized asset managers in the Netherlands and Germany, AUM under €2B, "
                "regulated under AIFMD/UCITS."
            ),
            "units_per_month_initial": (
                "We project 4 paying clients in month 1 — sales cycle is long (~3 months)."
            ),
            "team_initial": (
                "2 cofounders (ex-compliance officers) + 1 backend engineer, all in Amsterdam."
            ),
            "opex_salaries_monthly_fallback": (
                "Around €25-30k/month for three senior people, but please confirm with Amsterdam fintech rates."
            ),
            "founding_capital": "€500k angel round from two ex-fintech operators.",
            "marketing_budget_monthly": (
                "€5k/month, mostly industry events and targeted LinkedIn outreach."
            ),
            "launch_horizon_months": (
                "Launching in 6 months — we need regulatory product certification first."
            ),
            "monthly_churn_rate_fallback": (
                "B2B regulated software should be sticky — maybe 1%? Pure guess."
            ),
            "acquisition_cost_per_customer_fallback": (
                "Industry events and outbound are expensive — could be several thousand euros per client, "
                "but we have no reliable benchmark."
            ),
            "tax_rate": "Netherlands corporate ~25.8%, ignore for V1.",
            "language_preference": "English",
        },
        stated_facts={
            "revenue_streams[0].price_per_unit": StatedFact(
                value=499.0,
                unit="EUR/firm/month",
                tolerance_pct=10.0,
                note="Stated in idea: '€499/month per firm'.",
            ),
            "revenue_streams[0].units_per_month_initial": StatedFact(
                value=4.0,
                unit="paying firms/month",
                tolerance_pct=25.0,
                note="Founder projection: '4 paying clients in month 1'. Tighter tolerance not "
                "feasible for tiny integer counts.",
            ),
        },
        research_context=(
            "B2B regulatory-reporting SaaS for small/mid EU asset managers (AUM <€2B, NL/DE), "
            "€499/mo flat per firm. Team: 2 ex-compliance cofounders + 1 backend eng in Amsterdam. "
            "Founding capital €500k angel. Long sales cycle (~3 mo)."
        ),
        expected_ranges={
            "customer_dynamics.monthly_churn_rate": ResearchRange(
                metric_definition=(
                    "Monthly gross customer/logo churn rate for the Amsterdam B2B regulatory-reporting "
                    "SaaS, measured as small/mid EU asset-manager firms in the NL/DE target segment "
                    "that cancel or fail to renew a paid €499/month subscription during a calendar "
                    "month divided by paying firm accounts active at the start of that month, "
                    "excluding trials, implementation-only projects, seat changes, expansion/"
                    "contraction, reactivations, and involuntary payment failures later recovered."
                ),
                preferred_range_low=0.007,
                preferred_range_high=0.018,
                unit="rate/month",
                source_url="https://www.saas-capital.com/wp-content/uploads/2023/05/RB28WS1-2023-B2B-SaaS-Retention-Benchmarks.pdf",
                supporting_urls=[
                    "https://recurly.com/research/churn-rate-benchmarks/",
                    "https://customergauge.com/blog/average-churn-rate-by-industry",
                    "https://www.vitally.io/post/saas-churn-benchmarks",
                ],
                notes=(
                    "Firm-level logo churn for a compliance-critical, workflow-embedded B2B SaaS "
                    "with ~€6k ACV, not revenue churn. Regulatory reporting stickiness, switching "
                    "friction, and a 3-month sales cycle push churn below generic SMB SaaS, while "
                    "small/mid asset-manager customers and early-stage product risk keep it above "
                    "mature enterprise compliance-software best-in-class levels. tight ratio = 2.57x."
                ),
            ),
            "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
                metric_definition=(
                    "Blended customer acquisition cost per new paying asset-manager firm for the "
                    "Amsterdam B2B regulatory-reporting SaaS, calculated over a rolling quarter as "
                    "total cash sales-and-marketing acquisition spend plus the acquisition-attributable "
                    "portion of founder commercial compensation divided by new paying firm logos "
                    "acquired, excluding trials, implementation/onboarding delivery costs, customer "
                    "success, support, R&D, retention, and expansion spend."
                ),
                preferred_range_low=4500.0,
                preferred_range_high=12000.0,
                unit="EUR per new paying firm",
                source_url="https://www.benchmarkit.ai/2025benchmarks",
                supporting_urls=[
                    "https://firstpagesage.com/reports/saas-cac-payback-benchmarks/",
                    "https://stripe.com/resources/more/cac-in-saas",
                    "https://firstpagesage.com/reports/average-customer-acquisition-cost-cac-by-industry-b2b-edition-fc/",
                ],
                notes=(
                    "Founder-led sales into a narrow NL/DE compliance buyer set with a ~3-month "
                    "sales cycle and €5,988 ARR per firm. Anchored on B2B SaaS CAC payback logic: "
                    "roughly 11-24 months of gross-margin-adjusted MRR, with lower CAC from founder "
                    "networks and higher CAC from compliance events, outbound, and procurement "
                    "friction. tight ratio = 2.67x."
                ),
            ),
            "core.opex_salaries_monthly": ResearchRange(
                metric_definition=(
                    "Monthly gross employer-side salary cost for the initial Amsterdam team of 2 "
                    "full-time ex-compliance cofounders and 1 full-time backend engineer, measured "
                    "as recurring cash salary or management-fee payroll plus mandatory Dutch employer "
                    "payroll/social-security contributions, excluding equity, bonuses, commissions, "
                    "optional benefits, contractors, recruiting fees, office costs, equipment, "
                    "software, and marketing."
                ),
                preferred_range_low=20000.0,
                preferred_range_high=31000.0,
                unit="EUR/month",
                source_url="https://www.founded.in/en/news/hoe-bepaal-je-je-salaris-als-founder-5-vragen",
                supporting_urls=[
                    "https://www.glassdoor.com/Salaries/amsterdam-netherlands-senior-backend-engineer-salary-SRCH_IL.0%2C21_IM1112_KO22%2C45.htm",
                    "https://www.belastingdienst.nl/wps/wcm/connect/bldcontenten/belastingdienst/business/payroll_taxes/you_are_not_established_in_the_netherlands_are_you_required_to_withhold_payroll_taxes/when_you_are_going_to_withhold_payroll_taxes/calculating_payroll_taxes/rates/rates-2025/table-9-employed-persons-insurance-scheme-contributrions-2025",
                    "https://taxsummaries.pwc.com/netherlands/individual/other-taxes",
                ],
                notes=(
                    "Two seed-stage Dutch founder salaries ~€6-8k/month each plus one Amsterdam "
                    "senior backend engineer ~€70-100k/year gross; mandatory employer-side payroll "
                    "burden ~15-22% depending on contribution caps and classification, without adding "
                    "full benefits or equipment loading. Founder's fallback (€25-30k/mo) lands "
                    "in-range. tight ratio = 1.55x."
                ),
            ),
        },
    ),
    EndToEndEvalCase(
        id="sub-04",
        idea="B2C premium fitness coaching subscription delivered via mobile app, $49/month, US.",
        location="Austin, USA",
        currency="USD",
        known_facts={
            "pricing_model": "$49 per month, monthly billing, no annual discount.",
            "target_audience": (
                "Women 30-50 in the US into functional fitness; founder has 3000 Instagram followers in this niche."
            ),
            "units_per_month_initial": (
                "We project 100 paying subs in month 1, mostly from existing Instagram audience."
            ),
            "team_initial": (
                "1 founder (the coach) + 1 part-time content editor, both in Austin."
            ),
            "opex_salaries_monthly_fallback": (
                "Probably $8-10k/month total — founder pays herself $7k, editor $2k part-time. Benchmark Austin rates."
            ),
            "founding_capital": (
                "$80k from personal savings plus a $20k angel cheque from a former client."
            ),
            "marketing_budget_monthly": (
                "$4k/month, mostly Instagram boosted posts and a few influencer collaborations."
            ),
            "launch_horizon_months": "Launching in 2 months — app is in beta.",
            "monthly_churn_rate_fallback": (
                "Fitness apps have notoriously high churn — maybe 15-20%? Just industry folklore, no data."
            ),
            "acquisition_cost_per_customer_fallback": (
                "Mostly organic from Instagram so paid CAC is unclear — please benchmark."
            ),
            "tax_rate": "21% US federal, ignore state.",
            "language_preference": "English",
        },
        stated_facts={
            "revenue_streams[0].price_per_unit": StatedFact(
                value=49.0,
                unit="USD/subscriber/month",
                tolerance_pct=10.0,
                note="Stated in idea: '$49/month'.",
            ),
            "revenue_streams[0].units_per_month_initial": StatedFact(
                value=100.0,
                unit="paying subscribers/month",
                tolerance_pct=20.0,
                note="Founder projection: '100 paying subs in month 1'.",
            ),
        },
        research_context=(
            "B2C premium fitness-coaching mobile subscription, $49/mo, US. Target: women 30-50 "
            "into functional fitness. Founder has 3000 Instagram followers as warm audience. "
            "Team: 1 founder coach + 1 part-time content editor in Austin. Founding capital $100k. "
            "Marketing $4k/mo Instagram + influencer."
        ),
        expected_ranges={
            "customer_dynamics.monthly_churn_rate": ResearchRange(
                metric_definition=(
                    "Monthly gross paying-subscriber churn rate for the Austin-based B2C premium "
                    "fitness-coaching mobile subscription, measured as individual $49/month paid "
                    "subscribers in the US target segment of women aged 30-50 interested in "
                    "functional fitness who cancel or whose paid subscription expires during a "
                    "calendar month divided by paid subscribers active at the start of that month, "
                    "excluding free followers, trials that never convert, pauses, refunds after the "
                    "churn month, reactivations, and plan changes."
                ),
                preferred_range_low=0.08,
                preferred_range_high=0.20,
                unit="rate/month",
                source_url="https://www.revenuecat.com/state-of-subscription-apps-2025/",
                supporting_urls=[
                    "https://www.businessofapps.com/data/health-fitness-app-benchmarks/",
                    "https://adapty.io/blog/health-fitness-app-subscription-benchmarks/",
                    "https://recurly.com/research/churn-rate-benchmarks/",
                ],
                notes=(
                    "Paid mobile subscription churn, not free app retention or Instagram follower "
                    "retention. The $49/month coaching price is materially above typical "
                    "health-and-fitness app subscriptions, raising cancellation risk, while "
                    "founder-led coaching, functional-fitness specificity, and a 3,000-follower warm "
                    "audience should retain better than generic paid-social fitness apps. Founder's "
                    "fallback (15-20%) lands in upper half of range. tight ratio = 2.5x."
                ),
            ),
            "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
                metric_definition=(
                    "Blended customer acquisition cost per new paying subscriber for the Austin-based "
                    "B2C premium fitness-coaching mobile subscription, calculated over a rolling "
                    "month as total Instagram paid social, influencer, creative, attribution, and "
                    "acquisition-specific promotion spend divided by new individual $49/month paying "
                    "subscribers acquired in that month, excluding organic followers not attributable "
                    "to the campaign, unpaid trials that do not convert, refunds, retention, "
                    "reactivation, content production not used for acquisition, and founder coaching "
                    "delivery time."
                ),
                preferred_range_low=70.0,
                preferred_range_high=190.0,
                unit="USD per new paying subscriber",
                source_url="https://www.businessofapps.com/marketplace/user-acquisition/research/user-acquisition-costs/",
                supporting_urls=[
                    "https://www.businessofapps.com/ads/cpi/research/cost-per-install/",
                    "https://www.airbridge.io/en/blog/cost-per-trial-cost-per-subscription-subscription-app-ua-metrics",
                    "https://adapty.io/blog/health-fitness-app-subscription-benchmarks/",
                    "https://www.ugcfactory.io/blog/influencer-marketing-costs-prices-guide-for-2025",
                ],
                notes=(
                    "Acquisition mostly Instagram paid social and micro-influencer campaigns in US, "
                    "with some lift from founder's 3,000-follower warm audience. Translates US mobile "
                    "CPI and subscription-app trial/subscription conversion benchmarks into "
                    "paying-subscriber CAC; premium $49/month price allows higher bids but narrows "
                    "the conversion funnel. tight ratio = 2.71x."
                ),
            ),
            "core.opex_salaries_monthly": ResearchRange(
                metric_definition=(
                    "Monthly gross employer-side salary cost for the Austin initial team of 1 "
                    "full-time founder coach and 1 part-time content editor, measured as recurring "
                    "cash payroll plus required employer payroll taxes, excluding equity, owner "
                    "dividends, bonuses, contractor invoices outside the named role, optional "
                    "benefits, equipment, software, office costs, influencer payments, and marketing "
                    "spend."
                ),
                preferred_range_low=4500.0,
                preferred_range_high=9500.0,
                unit="USD/month",
                source_url="https://www.openvc.app/blog/startup-founder-salary",
                supporting_urls=[
                    "https://www.indeed.com/career/personal-trainer/salaries/Austin--TX",
                    "https://www.ziprecruiter.com/Salaries/Content-Editor-Salary-in-Austin%2CTX",
                    "https://www.hhs.texas.gov/sites/default/files/documents/fiscal-tax-compliance-federal-tax.pdf",
                    "https://www.twc.texas.gov/programs/unemployment-tax/tax-rates",
                ],
                notes=(
                    "Very lean founder salary ~$35-70k/year ($100k founding capital + $4k/mo "
                    "marketing constraint), plus part-time content editor at ~40-80 hours/month at "
                    "Austin-market hourly rates; employer-side payroll burden ~8-11% for FICA, FUTA, "
                    "and Texas unemployment taxes (no state income tax in TX), excluding benefits. "
                    "Founder's fallback ($8-10k/mo) lands in upper half of range. tight ratio = 2.11x."
                ),
            ),
        },
    ),
    EndToEndEvalCase(
        id="sub-05",
        idea="B2B construction project-management SaaS for UK SME contractors, £79/seat/month.",
        location="Manchester, United Kingdom",
        currency="GBP",
        known_facts={
            "pricing_model": "£79 per seat per month, monthly billing.",
            "target_audience": (
                "UK construction SMEs with £5-50M annual revenue and 20-200 employees."
            ),
            "units_per_month_initial": (
                "We project 20 paying seats in month 1 — about 2 customers averaging 10 seats each."
            ),
            "team_initial": (
                "3 cofounders (ex-construction industry) + 2 engineers, all in Manchester."
            ),
            "opex_salaries_monthly_fallback": (
                "About £30-40k/month for five UK-based people, but please use Manchester tech-salary data."
            ),
            "founding_capital": "£400k seed round closed two months ago.",
            "marketing_budget_monthly": (
                "£6k/month, split between trade-press ads and LinkedIn."
            ),
            "launch_horizon_months": "Launching in 3 months — currently in pilot with 2 contractors.",
            "monthly_churn_rate_fallback": (
                "Construction SMEs are sticky once they adopt — we expect under 5%, but pure guess."
            ),
            "acquisition_cost_per_customer_fallback": (
                "Industry-specific marketing is expensive — maybe £2k per customer? No reliable number."
            ),
            "tax_rate": "UK corporation tax ~25% (above £250k profit), ignore for V1.",
            "language_preference": "English",
        },
        stated_facts={
            "revenue_streams[0].price_per_unit": StatedFact(
                value=79.0,
                unit="GBP/seat/month",
                tolerance_pct=10.0,
                note="Stated in idea: '£79/seat/month'.",
            ),
            "revenue_streams[0].units_per_month_initial": StatedFact(
                value=20.0,
                unit="paying seats/month",
                tolerance_pct=20.0,
                note="Founder projection: '20 paying seats in month 1'.",
            ),
        },
        research_context=(
            "B2B construction project-management SaaS for UK SME contractors (£5-50M revenue, "
            "20-200 employees), £79/seat/mo. Team: 3 cofounders ex-construction + 2 engineers "
            "in Manchester. Founding capital £400k seed. Marketing £6k/mo trade press + LinkedIn."
        ),
        expected_ranges={
            "customer_dynamics.monthly_churn_rate": ResearchRange(
                metric_definition=(
                    "Monthly gross customer/logo churn rate for the Manchester B2B construction "
                    "project-management SaaS, measured as UK SME contractor company accounts in the "
                    "£5M-£50M revenue and 20-200 employee target segment that cancel or fail to "
                    "renew a paid £79/seat/month subscription during a calendar month divided by "
                    "paying company accounts active at the start of that month, excluding trials, "
                    "seat downgrades, seat expansion/contraction, reactivations, implementation-only "
                    "customers, and recovered payment failures."
                ),
                preferred_range_low=0.012,
                preferred_range_high=0.032,
                unit="rate/month",
                source_url="https://www.saas-capital.com/wp-content/uploads/2023/05/RB28WS1-2023-B2B-SaaS-Retention-Benchmarks.pdf",
                supporting_urls=[
                    "https://recurly.com/research/churn-rate-benchmarks/",
                    "https://churnzero.com/blog/saas-customer-retention-benchmarks/",
                    "https://chartmogul.com/reports/saas-retention-report/",
                ],
                notes=(
                    "Company-level logo churn, not seat-level churn or net revenue retention. "
                    "Construction project-management software is operationally sticky once adopted, "
                    "but UK SME contractors have higher business volatility and lower software "
                    "maturity than enterprise buyers; early-stage product and support risk keep churn "
                    "above mature mid-market SaaS. Founder's fallback (under 5%) slightly above upper "
                    "bound. tight ratio = 2.67x."
                ),
            ),
            "customer_dynamics.acquisition_cost_per_customer": ResearchRange(
                metric_definition=(
                    "Blended customer acquisition cost per new paying contractor-company account for "
                    "the Manchester B2B construction project-management SaaS, calculated over a "
                    "rolling quarter as total acquisition-specific trade press, LinkedIn, outbound, "
                    "demo, sales-tooling, and acquisition-attributable founder commercial time cost "
                    "divided by new paying company logos acquired, excluding trials, "
                    "implementation/onboarding delivery, customer success, support, retention, "
                    "expansion, R&D, and general overhead."
                ),
                preferred_range_low=1800.0,
                preferred_range_high=5200.0,
                unit="GBP per new paying company account",
                source_url="https://firstpagesage.com/marketing/average-cac-for-saas-businesses-by-industry-and-customer-type-fc/",
                supporting_urls=[
                    "https://www.maxio.com/saaspedia/cac-customer-acquisition-cost",
                    "https://stripe.com/resources/more/cac-in-saas",
                    "https://firstpagesage.com/reports/saas-cac-payback-benchmarks/",
                ],
                notes=(
                    "Founder-led sales with small £6k/month trade press and LinkedIn budget, targeting "
                    "SME contractors rather than enterprise construction groups. Range is above "
                    "generic SMB SaaS because the buyer is offline-heavy and demo-led, but below "
                    "enterprise construction software CAC because product is £79/seat/month and sold "
                    "by ex-construction founders with domain networks. Founder's fallback (~£2k) "
                    "lands at lower end. tight ratio = 2.89x."
                ),
            ),
            "core.opex_salaries_monthly": ResearchRange(
                metric_definition=(
                    "Monthly gross employer-side salary cost for the initial Manchester team of 3 "
                    "full-time ex-construction cofounders and 2 full-time engineers, measured as "
                    "recurring cash payroll plus mandatory UK employer National Insurance, excluding "
                    "equity, dividends, bonuses, commissions, optional benefits, pension top-ups "
                    "beyond statutory minimum assumptions, contractors, recruiting fees, office "
                    "costs, equipment, software, and marketing."
                ),
                preferred_range_low=20500.0,
                preferred_range_high=31000.0,
                unit="GBP/month",
                source_url="https://seedlegals.com/resources/2025-uk-founder-salaries-revealed/",
                supporting_urls=[
                    "https://www.glassdoor.co.uk/Salaries/manchester-senior-software-engineer-salary-SRCH_IL.0%2C10_IM1044_KO11%2C35.htm",
                    "https://embstalent.co.uk/2025-software-developer-salary-guide/",
                    "https://www.gov.uk/guidance/rates-and-thresholds-for-employers-2025-to-2026",
                ],
                notes=(
                    "£400k seed supports lean UK founder salaries ~£40-60k each, plus two Manchester "
                    "engineers with typical mid/senior outside-London market levels. Employer-side "
                    "payroll burden mainly UK employer National Insurance at 15% above secondary "
                    "threshold, no full benefits loading. Founder's fallback (£30-40k/mo) overlaps "
                    "upper end — slightly overestimates. tight ratio = 1.51x."
                ),
            ),
        },
    ),
]


# --- Helpers ------------------------------------------------------------


def format_research_request(case: EndToEndEvalCase, target_field: str) -> str:
    """Emit the TIGHT research prompt pre-filled for one (case, field) pair.

    Only valid for ``RESEARCHED_FIELDS``. ``STATED_FIELDS`` are not
    researched — they are scored by exact-match against
    ``case.stated_facts``.
    """
    if target_field not in RESEARCHED_FIELDS:
        raise ValueError(
            f"{target_field!r} is not a researched field. "
            f"STATED fields use stated_facts, not research ranges. "
            f"RESEARCHED_FIELDS = {RESEARCHED_FIELDS}"
        )
    field_human_name = FIELD_HUMAN_NAME[target_field]
    relevant_context = case.research_context or "(no extra context)"
    return f"""You are building a TIGHT 10th-90th percentile range for ONE financial parameter of a SPECIFIC startup idea. Your output is a single JSON object that will be committed to a Python eval dataset.

INPUTS:
- idea: {case.idea}
- location: {case.location}
- reporting_currency: {case.currency}
- target_field: {target_field}
- field_human_name: {field_human_name}
- relevant_context: {relevant_context}

TASK:
1. Write a one-sentence metric_definition that pins down EXACTLY what is being measured (segment, scope, gross vs net, recurring vs one-time). Avoid ambiguity.
2. Find at least 2 supporting sources. Prefer last 3 years and geography/segment-specific.
3. Produce a TIGHT range covering the 10th-90th percentile for THIS specific idea (anchored on the relevant_context). NOT an industry envelope.
4. Pick the strongest single source_url to cite.

OUTPUT (strict JSON, no commentary):
{{
  "metric_definition": "...",
  "preferred_range_low": <number>,
  "preferred_range_high": <number>,
  "unit": "<short string, e.g. 'USD per paying customer per month' or 'rate/month'>",
  "source_url": "<primary URL>",
  "supporting_urls": ["<url1>", "<url2>"],
  "notes": "<one short paragraph: assumptions, scope, caveats>"
}}

CONSTRAINTS:
- Range MUST be in {case.currency}.
- TIGHT: preferred_range_high / preferred_range_low <= 3. If you cannot honestly narrow below 3x with the sources you found, submit the tightest defensible range and add "low_confidence: true" to notes — do NOT widen artificially.
- For aggregates (e.g. opex_salaries_monthly): pick a typical team composition based on the case's team size and location, then range the TOTAL — not per-component.
- For rates (churn): unit "rate/month" means 0.05 = 5%.
"""


def all_research_requests() -> list[tuple[str, str, str]]:
    """All 15 (case_id, target_field, prompt) tuples for batch dispatch."""
    return [
        (case.id, field, format_research_request(case, field))
        for case in EVAL_CASES
        for field in RESEARCHED_FIELDS
    ]


def cases_missing_ranges() -> list[tuple[str, list[str]]]:
    """List (case_id, missing_researched_field_paths) for cases incomplete."""
    out: list[tuple[str, list[str]]] = []
    for case in EVAL_CASES:
        missing = [f for f in RESEARCHED_FIELDS if f not in case.expected_ranges]
        if missing:
            out.append((case.id, missing))
    return out


def cases_missing_stated_facts() -> list[tuple[str, list[str]]]:
    """List (case_id, missing_stated_field_paths). Should always be empty
    in committed code — stated_facts are hand-authored at case creation."""
    out: list[tuple[str, list[str]]] = []
    for case in EVAL_CASES:
        missing = [f for f in STATED_FIELDS if f not in case.stated_facts]
        if missing:
            out.append((case.id, missing))
    return out


__all__ = [
    "STATED_FIELDS",
    "RESEARCHED_FIELDS",
    "CRITICAL_FIELDS",
    "FIELD_HUMAN_NAME",
    "StatedFact",
    "ResearchRange",
    "EndToEndEvalCase",
    "EVAL_CASES",
    "format_research_request",
    "all_research_requests",
    "cases_missing_ranges",
    "cases_missing_stated_facts",
]
