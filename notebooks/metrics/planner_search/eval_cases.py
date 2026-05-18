"""Golden eval cases for the planner search-quality section.

20 (idea, target_field) pairs across 5 business profiles. Each case targets
ONE specific, searchable metric — typically a single component of a larger
aggregate (e.g. one role's salary, one budget line of total marketing OPEX),
matching what the planner actually searches for in production after
component decomposition.

Goldens were rebuilt with explicit metric definitions and segment-fit
markers via a search-grounded LLM with verified sources. See the rebuild
prompt in chat history.

Fields:
- ``metric_definition``: one-sentence exact definition of what is measured.
- ``preferred_range_low/_high``: realistic 10th–90th percentile.
- ``segment_fit``: "high" if local + segment-specific data was found;
  "medium" if segment but not location; "low" if only global / off-segment
  extrapolation.
- ``golden_note``: assumptions, scope, caveats (≤25 words).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SegmentFit = Literal["high", "medium", "low"]


class PlannerSearchEvalCase(BaseModel):
    """One (idea, target_field) -> golden range test case."""

    id: str = Field(..., description="Short ID (profile prefix + case number)")
    profile: str = Field(..., description="Business profile name")
    idea: str = Field(..., description="One-line description fed as BusinessIdea.description")
    location: str = Field(..., description="City and country anchor for searches")
    idea_currency: str = Field(
        ...,
        min_length=3,
        max_length=3,
        description="ISO 4217 reporting currency for the BusinessIdea",
    )
    target_field: str = Field(
        ..., description="BusinessSchema dotted path the planner will search for"
    )
    target_field_short: str = Field(
        ..., description="Leaf name of target_field, used by refine_search_query"
    )
    is_monetary: bool = Field(
        ..., description="True if golden value is a money amount; False for rates"
    )

    # Golden benchmark with explicit metric scoping
    metric_definition: str = Field(
        ..., description="One sentence stating EXACTLY what is being measured"
    )
    preferred_range_low: float = Field(..., description="Lower bound of acceptable value range")
    preferred_range_high: float = Field(..., description="Upper bound of acceptable value range")
    unit: str = Field(..., description="Display unit for the range")
    segment_fit: SegmentFit = Field(
        ...,
        description="Source quality: high (local+segment) / medium (segment, no location) "
        "/ low (global extrapolation)",
    )
    golden_note: str = Field(
        default="",
        description="Assumptions, scope, caveats — short (≤25 words)",
    )
    sources: list[str] = Field(
        default_factory=list, description="URLs that support the golden range"
    )


EVAL_CASES: list[PlannerSearchEvalCase] = [
    # --- marketplace_platform ---
    PlannerSearchEvalCase(
        id="mp-01",
        profile="marketplace_platform",
        idea="Online tutoring marketplace in São Paulo, we take 12% commission per lesson.",
        location="São Paulo, Brazil",
        idea_currency="BRL",
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        is_monetary=True,
        metric_definition=(
            "Full cost to acquire one paying B2C tutoring student who completes at least "
            "one paid lesson, including signup-to-paid conversion losses."
        ),
        preferred_range_low=600.0,
        preferred_range_high=2400.0,
        unit="BRL per paying student",
        segment_fit="low",
        golden_note=(
            "No São Paulo tutoring marketplace CAC found; uses consumer education proxies, "
            "excluding universities and corporate training."
        ),
        sources=[
            "https://focus-digital.co/average-customer-acquisition-cost-for-online-education/",
            "https://firstpagesage.com/reports/average-cac-by-industry-b2c-edition/",
        ],
    ),
    PlannerSearchEvalCase(
        id="mp-02",
        profile="marketplace_platform",
        idea="P2P car sharing app in Madrid, 20% cut per rental.",
        location="Madrid, Spain",
        idea_currency="EUR",
        target_field="core.opex_marketing_monthly",
        target_field_short="opex_marketing_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly paid media budget for Google Ads and Meta Ads for an early-stage "
            "Madrid P2P car sharing marketplace."
        ),
        preferred_range_low=4000.0,
        preferred_range_high=16000.0,
        unit="EUR/month",
        segment_fit="medium",
        golden_note=(
            "Paid media only; excludes agency, creative, tools, PR, and referral incentives."
        ),
        sources=[
            "https://www.get-ryze.ai/blog/google-ads-budget-startups-how-much-invest",
            "https://www.get-ryze.ai/blog/meta-ads-budget-startups-first-90-days-guide",
        ],
    ),
    PlannerSearchEvalCase(
        id="mp-03",
        profile="marketplace_platform",
        idea="Auction website for collectibles, 10% seller fee.",
        location="London, UK",
        idea_currency="GBP",
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly fully-loaded employer cost for one senior backend engineer in London, "
            "including gross salary, employer taxes, pension, and benefits."
        ),
        preferred_range_low=8000.0,
        preferred_range_high=13500.0,
        unit="GBP/month",
        segment_fit="high",
        golden_note="Senior backend salary uplifted for UK employer NI, pension, and benefits.",
        sources=[
            "https://www.careercheck.io/s/salary/backend-engineer/london",
            "https://www.gov.uk/guidance/work-out-an-employees-national-insurance-contributions",
        ],
    ),
    PlannerSearchEvalCase(
        id="mp-04",
        profile="marketplace_platform",
        idea="Freelance designer marketplace, 15% per project.",
        location="Berlin, Germany",
        idea_currency="EUR",
        target_field="core.capex_initial",
        target_field_short="capex_initial",
        is_monetary=True,
        metric_definition=(
            "One-time external MVP development cost for a mid-quality two-sided web "
            "marketplace, including design, frontend, backend, and initial QA."
        ),
        preferred_range_low=45000.0,
        preferred_range_high=130000.0,
        unit="EUR",
        segment_fit="medium",
        golden_note=(
            "Berlin-specific MVP data limited; estimate reflects German/EU web marketplace "
            "development pricing."
        ),
        sources=[
            "https://www.goodfirms.co/blog/software-development-costs-in-germany",
            "https://www.integritsol.de/en/app-development-costs",
        ],
    ),
    # --- project_contract ---
    PlannerSearchEvalCase(
        id="pc-01",
        profile="project_contract",
        idea="Management consulting agency, 6-month engagements at $200k.",
        location="Toronto, Canada",
        idea_currency="CAD",
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly fully-loaded employer cost for one senior management consultant in "
            "Toronto, including gross salary, payroll contributions, and benefits."
        ),
        preferred_range_low=10500.0,
        preferred_range_high=17500.0,
        unit="CAD/month",
        segment_fit="high",
        golden_note="Uses Toronto senior consultant salary, excluding partner-level compensation.",
        sources=[
            "https://www.glassdoor.ca/Salaries/toronto-on-senior-management-consultant-salary-SRCH_IL.0%2C10_IM976_KO11%2C39.htm",
            "https://www.deel.com/blog/employer-costs-for-an-employee-in-canada/",
        ],
    ),
    PlannerSearchEvalCase(
        id="pc-02",
        profile="project_contract",
        idea="Custom software dev shop, projects $80k-$250k.",
        location="Berlin, Germany",
        idea_currency="EUR",
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly fully-loaded employer cost for one senior software developer in Berlin, "
            "including gross salary, employer social contributions, and benefits."
        ),
        preferred_range_low=8500.0,
        preferred_range_high=13500.0,
        unit="EUR/month",
        segment_fit="high",
        golden_note=(
            "Berlin senior developer salary uplifted for German employer social charges "
            "and benefits."
        ),
        sources=[
            "https://www.glassdoor.com/Salaries/berlin-germany-senior-software-engineer-salary-SRCH_IL.0%2C14_IM1020_KO15%2C39.htm",
            "https://www.deel.com/blog/employer-costs-for-an-employee-in-germany/",
        ],
    ),
    PlannerSearchEvalCase(
        id="pc-03",
        profile="project_contract",
        idea="Architecture studio for commercial buildings, $300k-$2M per project.",
        location="Toronto, Canada",
        idea_currency="CAD",
        target_field="core.opex_rent_utilities_monthly",
        target_field_short="opex_rent_utilities_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly rent plus utilities for approximately 150 sqm of central Toronto "
            "professional office space, including service charges, internet, and utilities."
        ),
        preferred_range_low=6000.0,
        preferred_range_high=11000.0,
        unit="CAD/month",
        segment_fit="high",
        golden_note="Assumes roughly 1,615 sqft central office; all-in occupancy, not base rent alone.",
        sources=[
            "https://www.squarefoot.com/office-space/on/toronto",
            "https://nmrk.imgix.net/uploads/fields/pdf-market-reports/1Q26-Toronto-Office-Market-Report.pdf",
        ],
    ),
    PlannerSearchEvalCase(
        id="pc-04",
        profile="project_contract",
        idea="Branding agency, identity packages $150k.",
        location="New York, USA",
        idea_currency="USD",
        target_field="core.opex_marketing_monthly",
        target_field_short="opex_marketing_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly paid lead-generation and agency-acquired-leads budget for a New York "
            "B2B branding agency, excluding broader marketing OPEX."
        ),
        preferred_range_low=5000.0,
        preferred_range_high=25000.0,
        unit="USD/month",
        segment_fit="medium",
        golden_note=(
            "Lead generation only; excludes brand marketing, events, content team, and "
            "general agency overhead."
        ),
        sources=[
            "https://www.cleverly.co/blog/b2b-lead-generation-agency-cost",
            "https://prospeo.io/s/b2b-lead-generation-agency",
        ],
    ),
    # --- subscription_recurring ---
    PlannerSearchEvalCase(
        id="sr-01",
        profile="subscription_recurring",
        idea="B2B marketing analytics SaaS, $99/seat/month.",
        location="Belgrade, Serbia",
        idea_currency="EUR",
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        is_monetary=True,
        metric_definition=(
            "Full cost to acquire one paying SMB customer for a B2B marketing analytics "
            "SaaS, including marketing and sales conversion losses."
        ),
        preferred_range_low=300.0,
        preferred_range_high=1200.0,
        unit="EUR per paying SMB customer",
        segment_fit="medium",
        golden_note="Global SMB SaaS CAC converted to EUR; no Belgrade-specific SaaS CAC found.",
        sources=[
            "https://www.gtm8020.com/blog/customer-acquisition-cost-statistics",
            "https://prospeo.io/s/b2b-saas-cac",
        ],
    ),
    PlannerSearchEvalCase(
        id="sr-02",
        profile="subscription_recurring",
        idea="B2C language learning app, $20/mo subscription.",
        location="Berlin, Germany",
        idea_currency="EUR",
        target_field="customer_dynamics.monthly_churn_rate",
        target_field_short="monthly_churn_rate",
        is_monetary=False,
        metric_definition=(
            "Monthly customer churn rate for paying B2C language-learning app subscribers, "
            "measured as percent of paying subscribers lost per month."
        ),
        preferred_range_low=6.0,
        preferred_range_high=16.0,
        unit="% per month",
        segment_fit="medium",
        golden_note=(
            "Monthly-plan-heavy apps churn higher; annual billing lowers observed monthly churn."
        ),
        sources=[
            "https://adapty.io/blog/education-app-subscription-benchmarks/",
            "https://www.revenuecat.com/state-of-subscription-apps/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sr-03",
        profile="subscription_recurring",
        idea="Project management SaaS for small teams.",
        location="Austin, Texas, USA",
        idea_currency="USD",
        target_field="core.opex_rent_utilities_monthly",
        target_field_short="opex_rent_utilities_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly rent plus utilities for approximately 10-person Austin tech startup "
            "office space, including operating expenses, internet, and utilities."
        ),
        preferred_range_low=4500.0,
        preferred_range_high=11000.0,
        unit="USD/month",
        segment_fit="high",
        golden_note=(
            "Assumes roughly 1,500–2,000 sqft traditional office or equivalent private "
            "startup office."
        ),
        sources=[
            "https://aquilacommercial.com/learning-center/cost-to-lease-office-space-austin-tx/",
            "https://www.austintenantadvisors.com/blog/how-much-does-office-space-cost-in-austin-tx/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sr-04",
        profile="subscription_recurring",
        idea="Newsletter platform, creators sell paid subscriptions at $9/mo.",
        location="London, UK",
        idea_currency="GBP",
        target_field="customer_dynamics.monthly_churn_rate",
        target_field_short="monthly_churn_rate",
        is_monetary=False,
        metric_definition=(
            "Monthly customer churn rate for low-ticket paid newsletter subscribers, "
            "measured as percent of paying subscribers lost per month."
        ),
        preferred_range_low=3.0,
        preferred_range_high=9.0,
        unit="% per month",
        segment_fit="medium",
        golden_note=(
            "Paid newsletter churn benchmark; location has limited effect compared with "
            "niche and creator loyalty."
        ),
        sources=[
            "https://whop.com/blog/newsletter-statistics/",
            "https://count.co/metric/newsletter-subscriber-churn",
        ],
    ),
    PlannerSearchEvalCase(
        id="sr-05",
        profile="subscription_recurring",
        idea="Cybersecurity monitoring SaaS for SMBs, $250/mo.",
        location="Tel Aviv, Israel",
        idea_currency="USD",
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        is_monetary=True,
        metric_definition=(
            "Full cost to acquire one paying SMB customer for cybersecurity monitoring "
            "SaaS, including marketing, sales, trials, and conversion losses."
        ),
        preferred_range_low=700.0,
        preferred_range_high=2500.0,
        unit="USD per paying SMB customer",
        segment_fit="medium",
        golden_note="Uses SMB cybersecurity SaaS proxies; no Tel Aviv-specific CAC benchmark found.",
        sources=[
            "https://firstpagesage.com/marketing/average-cac-for-saas-businesses-by-industry-and-customer-type-fc/",
            "https://www.involvedigital.com/insights/google-ads-b2b-saas",
        ],
    ),
    # --- transactional_retail ---
    PlannerSearchEvalCase(
        id="tr-01",
        profile="transactional_retail",
        idea="Coffee shop chain, average ticket $8.",
        location="Lisbon, Portugal",
        idea_currency="EUR",
        target_field="core.opex_rent_utilities_monthly",
        target_field_short="opex_rent_utilities_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly rent plus utilities for approximately 80 sqm of central Lisbon coffee "
            "shop retail space, including service charges and utilities."
        ),
        preferred_range_low=2800.0,
        preferred_range_high=7000.0,
        unit="EUR/month",
        segment_fit="high",
        golden_note=(
            "Central retail premises; excludes luxury-prime flagship locations and large "
            "tourist-zone units."
        ),
        sources=[
            "https://www.companyspace.com/portugal/rent/shops/lisbon",
            "https://www.idealista.pt/en/geo/arrendar-lojas_ou_armazens/centro-historico-de-lisboa/",
        ],
    ),
    PlannerSearchEvalCase(
        id="tr-02",
        profile="transactional_retail",
        idea="Online clothing store, average order value $65.",
        location="Mexico City, Mexico",
        idea_currency="MXN",
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        is_monetary=True,
        metric_definition=(
            "Full blended paid-plus-organic acquisition cost to acquire one paying D2C "
            "fashion ecommerce customer in Mexico City."
        ),
        preferred_range_low=900.0,
        preferred_range_high=2400.0,
        unit="MXN per paying customer",
        segment_fit="medium",
        golden_note=(
            "Global fashion ecommerce CAC converted to MXN; Mexico-specific blended full "
            "CAC unavailable."
        ),
        sources=[
            "https://eightx.co/blog/average-cac-ecommerce-vertical",
            "https://www.retainful.com/blog/customer-acquisition-cost-ecommerce",
        ],
    ),
    PlannerSearchEvalCase(
        id="tr-03",
        profile="transactional_retail",
        idea="Specialty tea ecommerce, US-based.",
        location="United States",
        idea_currency="USD",
        target_field="core.opex_marketing_monthly",
        target_field_short="opex_marketing_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly paid media budget for Google Ads and Meta Ads for an early-stage US "
            "D2C specialty tea ecommerce brand."
        ),
        preferred_range_low=3000.0,
        preferred_range_high=15000.0,
        unit="USD/month",
        segment_fit="medium",
        golden_note=(
            "Paid ads only; excludes agency fees, email/SMS tools, influencers, content, "
            "and creative production."
        ),
        sources=[
            "https://eightx.co/blog/average-ad-spend-percent-revenue-by-stage",
            "https://www.get-ryze.ai/blog/meta-ads-budget-planning-how-much-spend-2026",
        ],
    ),
    PlannerSearchEvalCase(
        id="tr-04",
        profile="transactional_retail",
        idea="Fast casual restaurant, 200 customers/day, $14 average.",
        location="Warsaw, Poland",
        idea_currency="PLN",
        target_field="core.opex_rent_utilities_monthly",
        target_field_short="opex_rent_utilities_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly rent plus utilities for approximately 100 sqm of central Warsaw fast "
            "casual restaurant space, including service charges and utilities."
        ),
        preferred_range_low=12000.0,
        preferred_range_high=28000.0,
        unit="PLN/month",
        segment_fit="high",
        golden_note=(
            "Central restaurant-capable unit; excludes prime mall food-court and luxury "
            "high-street leases."
        ),
        sources=[
            "https://www.companyspace.com/poland/rent/shops/warsaw",
            "https://okeask.com/en/property/10522-lokal-gastronomiczny-lub-handlowy",
        ],
    ),
    # --- unit_production ---
    PlannerSearchEvalCase(
        id="up-01",
        profile="unit_production",
        idea="E-scooter manufacturer, wholesale $400/unit.",
        location="Shenzhen, China",
        idea_currency="USD",
        target_field="revenue_streams[0].variable_cost_per_unit",
        target_field_short="variable_cost_per_unit",
        is_monetary=True,
        metric_definition=(
            "Fully-loaded variable COGS per entry-level electric scooter, including BOM, "
            "assembly, packaging, outbound freight, and duties."
        ),
        preferred_range_low=230.0,
        preferred_range_high=360.0,
        unit="USD/unit",
        segment_fit="high",
        golden_note=(
            "For $400 wholesale entry-level scooter; includes freight and duty load, "
            "not BOM alone."
        ),
        sources=[
            "https://jingsourcing.com/p/b35-china-electric-scooter-manufacturers/",
            "https://gyroorboard.com/blogs/learn-with-gyroor/electric-scooter-manufacturing-cost-a-deep-dive-into-production-expenses",
        ],
    ),
    PlannerSearchEvalCase(
        id="up-02",
        profile="unit_production",
        idea="Furniture workshop making chairs and tables for retailers.",
        location="Ho Chi Minh City, Vietnam",
        idea_currency="USD",
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly fully-loaded employer cost for one skilled carpenter in Ho Chi Minh "
            "City, including gross wage, statutory contributions, and benefits."
        ),
        preferred_range_low=450.0,
        preferred_range_high=850.0,
        unit="USD/month",
        segment_fit="high",
        golden_note=(
            "Gross carpenter wage uplifted for Vietnam employer insurance contributions "
            "and modest benefits."
        ),
        sources=[
            "https://www.erieri.com/salary/job/rough-carpenter/vietnam/ho-chi-minh-city",
            "https://www.betterhr.com/tools/vietnam-payroll-calculator",
        ],
    ),
    PlannerSearchEvalCase(
        id="up-03",
        profile="unit_production",
        idea="Microbrewery selling cases of beer to bars, $30/case.",
        location="Berlin, Germany",
        idea_currency="EUR",
        target_field="core.capex_initial",
        target_field_short="capex_initial",
        is_monetary=True,
        metric_definition=(
            "Capital cost of brewing equipment for a roughly 500-liter craft brewery, "
            "including tanks, kettle, fermenters, and chiller only."
        ),
        preferred_range_low=60000.0,
        preferred_range_high=160000.0,
        unit="EUR",
        segment_fit="medium",
        golden_note=(
            "Equipment-only estimate; excludes Berlin fit-out, licenses, deposits, "
            "installation labor, and initial inventory."
        ),
        sources=[
            "https://brovarni.com/breweries-units-catalog/brewhouse-500-liters/minibrewery-b500-500liters/",
            "https://www.micetgroup.com/micro-brewery-setup-the-ultimate-guide-to-starting-your-own-brewery/",
        ],
    ),
]

assert len(EVAL_CASES) == 20, f"expected 20 cases, got {len(EVAL_CASES)}"

__all__ = ["EVAL_CASES", "PlannerSearchEvalCase", "SegmentFit"]
