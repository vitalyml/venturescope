"""Subscription-only eval set — 20 cases focused on subscription_recurring.

Golden ranges, `segment_fit`, `golden_note`, and `sources` were filled by an
external search-grounded agent based on the prompt in chat history.

Locations, currencies, `target_field`, and `metric_definition` are
intentionally diverse so the external agent did meaningful work per case.
"""

from __future__ import annotations

from eval_cases import PlannerSearchEvalCase

SUBSCRIPTION_EVAL_CASES: list[PlannerSearchEvalCase] = [
    PlannerSearchEvalCase(
        id="sub-01",
        profile="subscription_recurring",
        idea="B2C meditation and mindfulness mobile app, monthly subscription.",
        location="Los Angeles, USA",
        idea_currency="USD",
        target_field="customer_dynamics.monthly_churn_rate",
        target_field_short="monthly_churn_rate",
        is_monetary=False,
        metric_definition=(
            "Monthly logo churn rate (share of paying subscribers who cancel within a "
            "calendar month) for a B2C meditation app on a monthly plan, in percent."
        ),
        preferred_range_low=5.5,
        preferred_range_high=13.5,
        unit="%",
        segment_fit="medium",
        golden_note=(
            "US/global wellness-app churn proxy; meditation benchmarks center near 8%, "
            "with monthly app cohorts wider after onboarding."
        ),
        sources=[
            "https://recurly.com/research/churn-rate-benchmarks/",
            "https://www.revenuecat.com/state-of-subscription-apps-2025/",
            "https://retentioncheck.com/churn-benchmarks/meditation-apps",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-02",
        profile="subscription_recurring",
        idea="B2B HR analytics SaaS for SMBs (≤200 employees).",
        location="Berlin, Germany",
        idea_currency="EUR",
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        is_monetary=True,
        metric_definition=(
            "Marketing-only CAC (paid media + content + tools) per paying SMB customer "
            "for a B2B HR analytics SaaS sold self-serve through paid channels. "
            "Excludes sales rep fully-loaded cost."
        ),
        preferred_range_low=250.0,
        preferred_range_high=950.0,
        unit="EUR per paying SMB customer",
        segment_fit="low",
        golden_note=(
            "Self-serve SMB SaaS paid-channel CAC, sales payroll excluded; USD "
            "benchmarks converted at ≈0.92 EUR/USD."
        ),
        sources=[
            "https://www.poweredbysearch.com/learn/b2b-saas-cac-benchmarks/",
            "https://cactusmarketing.io/benchmarks/b2b-cac-benchmarks",
            "https://www.sona.com/blog/b2b-saas-marketing-benchmarks-key-metrics-insights-and-best-practices",
            "https://www.saashero.net/strategy/b2b-saas-cac-benchmarks-2026/",
            "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/eurofxref-graph-usd.en.html",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-03",
        profile="subscription_recurring",
        idea="Consumer VPN service, monthly individual plan.",
        location="London, UK",
        idea_currency="GBP",
        target_field="revenue_streams[0].price_per_unit",
        target_field_short="price_per_unit",
        is_monetary=True,
        metric_definition=(
            "Typical monthly retail price (no annual discount) of an individual "
            "consumer VPN subscription in the UK market in 2025."
        ),
        preferred_range_low=8.5,
        preferred_range_high=13.5,
        unit="GBP/month",
        segment_fit="high",
        golden_note=(
            "UK one-month, no annual discount; major VPN providers cluster around "
            "£9.5–£12.5/month."
        ),
        sources=[
            "https://www.expertreviews.co.uk/technology/vpns/expressvpn-costs-pricing-plans",
            "https://www.expertreviews.co.uk/vpns/nordvpn-pricing-costs-and-plans-explained",
            "https://www.makeuseof.com/yearly-cost-vpn/",
            "https://www.forbes.com/uk/advisor/business/vpn-cost/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-04",
        profile="subscription_recurring",
        idea="Weekly meal-kit subscription delivered to home.",
        location="Paris, France",
        idea_currency="EUR",
        target_field="core.variable_cost_per_unit",
        target_field_short="variable_cost_per_unit",
        is_monetary=True,
        metric_definition=(
            "Variable COGS per active subscriber per month for a French meal-kit "
            "subscription (food ingredients + packaging + last-mile delivery), "
            "excluding fixed warehouse and salaried staff."
        ),
        preferred_range_low=110.0,
        preferred_range_high=190.0,
        unit="EUR per subscriber/month",
        segment_fit="medium",
        golden_note=(
            "France meal-kit price proxy; COGS includes ingredients, packaging and "
            "delivery, excluding warehouse and salaried staff."
        ),
        sources=[
            "https://www.hellofresh.fr/panier-repas",
            "https://www.quitoque.fr/nos-paniers",
            "https://financialreports.eu/filings/hellofresh-se/annual-report/2024/977910/",
            "https://kitchennmbrs.app/en/knowledge-base/delivery-dark-kitchen/how-do-i-calculate-the-margin-on-a-meal-kit-or-cooking-package-i-deliver",
            "https://search.co/blog/subscription-meal-kits-market-research-report",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-05",
        profile="subscription_recurring",
        idea="B2B SaaS developer-tools platform, team plan billing.",
        location="Toronto, Canada",
        idea_currency="CAD",
        target_field="core.opex_marketing_monthly",
        target_field_short="opex_marketing_monthly",
        is_monetary=True,
        metric_definition=(
            "Total monthly paid-media budget (Google + LinkedIn + sponsored content) "
            "for an early-stage B2B developer-tools SaaS targeting engineering teams "
            "in North America."
        ),
        preferred_range_low=8000.0,
        preferred_range_high=35000.0,
        unit="CAD/month",
        segment_fit="low",
        golden_note=(
            "Early-stage North America B2B SaaS paid media plus sponsored content; "
            "salaries excluded; USD guidance converted to CAD."
        ),
        sources=[
            "https://saastorm.io/blog/b2b-saas-marketing-budget/",
            "https://www.saashero.net/strategy/allocate-b2b-saas-marketing-budget/",
            "https://www.averi.ai/how-to/b2b-saas-content-marketing-budget-how-to-allocate-by-stage",
            "https://gogreymatter.com/blog/marketing-budget-benchmarks-b2b/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-06",
        profile="subscription_recurring",
        idea="Online language-learning subscription app (Spanish/Catalan).",
        location="Barcelona, Spain",
        idea_currency="EUR",
        target_field="customer_dynamics.monthly_churn_rate",
        target_field_short="monthly_churn_rate",
        is_monetary=False,
        metric_definition=(
            "Monthly logo churn rate for a B2C language-learning app on a monthly "
            "subscription plan, after the first paid month, in percent."
        ),
        preferred_range_low=7.0,
        preferred_range_high=16.0,
        unit="%",
        segment_fit="medium",
        golden_note=(
            "Education/language app churn proxy after first paid month; monthly-plan "
            "subscribers churn faster than annual cohorts."
        ),
        sources=[
            "https://retentioncheck.com/churn-benchmarks/language-learning-apps",
            "https://www.revenuecat.com/state-of-subscription-apps-2025/",
            "https://recurly.com/research/churn-rate-benchmarks/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-07",
        profile="subscription_recurring",
        idea="Pet-food subscription box (premium dry food for dogs).",
        location="Amsterdam, Netherlands",
        idea_currency="EUR",
        target_field="core.variable_cost_per_unit",
        target_field_short="variable_cost_per_unit",
        is_monetary=True,
        metric_definition=(
            "Variable COGS per active subscriber per month for a Dutch premium dog-food "
            "subscription (food + packaging + courier delivery), excluding fixed costs."
        ),
        preferred_range_low=24.0,
        preferred_range_high=65.0,
        unit="EUR per subscriber/month",
        segment_fit="medium",
        golden_note=(
            "Dutch premium kibble and pet-food subscription proxy; includes food, "
            "packaging, courier delivery; excludes fixed operations."
        ),
        sources=[
            "https://www.purepetfood.com/nl",
            "https://www.ultrapremiumdirect.nl/abonnement/hond/",
            "https://www.justrussel.com/nl",
            "https://getproductiv.com/blog/subscription-box-pricing-guide",
            "https://sunforce.finance/guides/pet-products",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-08",
        profile="subscription_recurring",
        idea="Niche music-streaming service for jazz and classical fans.",
        location="Stockholm, Sweden",
        idea_currency="SEK",
        target_field="customer_dynamics.monthly_churn_rate",
        target_field_short="monthly_churn_rate",
        is_monetary=False,
        metric_definition=(
            "Monthly logo churn rate for a niche consumer music-streaming subscription "
            "with a small but engaged user base, on a monthly plan, in percent."
        ),
        preferred_range_low=3.5,
        preferred_range_high=9.0,
        unit="%",
        segment_fit="medium",
        golden_note=(
            "Music-streaming churn proxy; niche catalog has weaker playlist lock-in "
            "than Spotify but more engaged users."
        ),
        sources=[
            "https://retentioncheck.com/churn-benchmarks/music-streaming",
            "https://retentioncheck.com/churn-benchmarks/streaming-services",
            "https://recurly.com/research/churn-rate-benchmarks/",
            "https://www.deloitte.com/global/en/Industries/tmt/perspectives/digital-media-trends-consumption-habits-survey.html",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-09",
        profile="subscription_recurring",
        idea="Monthly beauty/skincare subscription box for women 25–40.",
        location="Sydney, Australia",
        idea_currency="AUD",
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        is_monetary=True,
        metric_definition=(
            "Marketing-only CAC per paying subscriber (paid social + influencer + "
            "referral incentives) for an Australian B2C beauty box, excluding any "
            "internal salaried sales/marketing headcount cost."
        ),
        preferred_range_low=70.0,
        preferred_range_high=220.0,
        unit="AUD per paying subscriber",
        segment_fit="low",
        golden_note=(
            "US subscription-box/beauty CAC converted to AUD; paid social, influencer, "
            "referrals included; salaries excluded."
        ),
        sources=[
            "https://dojobusiness.com/blogs/news/subscription-box-cac",
            "https://www.attnagency.com/blog/dtc-profitability-benchmarks-2026",
            "https://www.attnagency.com/blog/cac-benchmarks",
            "https://www.hycos.ai/benchmarks/dtc-customer-acquisition-cost/2026",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-10",
        profile="subscription_recurring",
        idea="Paid subscription newsletter on personal finance for US retail investors.",
        location="New York, USA",
        idea_currency="USD",
        target_field="revenue_streams[0].price_per_unit",
        target_field_short="price_per_unit",
        is_monetary=True,
        metric_definition=(
            "Typical monthly subscription price for a paid B2C finance newsletter "
            "(individual reader plan, monthly billing) in the US in 2025."
        ),
        preferred_range_low=5.0,
        preferred_range_high=30.0,
        unit="USD/month",
        segment_fit="medium",
        golden_note=(
            "Paid newsletter benchmarks plus finance examples; individual monthly "
            "billing, not institutional research subscriptions."
        ),
        sources=[
            "https://nicheindex.co/substack-pricing-benchmarks",
            "https://newslettercircle.com/substack-report/",
            "https://www.moneyletter.com/subscribe/",
            "https://support.substack.com/hc/en-us/articles/360037607131-How-much-does-Substack-cost",
            "https://stockanalysis.com/article/stock-investing-newsletters/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-11",
        profile="subscription_recurring",
        idea="Mobile fitness/workout app on a monthly subscription.",
        location="Mexico City, Mexico",
        idea_currency="MXN",
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        is_monetary=True,
        metric_definition=(
            "Marketing-only CAC per paying subscriber (paid social + ASO + influencer) "
            "for a B2C fitness app in Mexico, monthly plan, excluding employee costs."
        ),
        preferred_range_low=300.0,
        preferred_range_high=1400.0,
        unit="MXN per paying subscriber",
        segment_fit="low",
        golden_note=(
            "Fitness app paid-acquisition benchmarks converted at ≈17 MXN/USD; "
            "includes media, ASO tools, influencer spend; excludes employees."
        ),
        sources=[
            "https://adapty.io/blog/customer-acquisition-cost/",
            "https://www.airbridge.io/blog/cost-per-trial-cost-per-subscription-subscription-app-ua-metrics-fitness-app",
            "https://www.farabiulder.com/blog/typical-customer-acquisition-cost",
            "https://dojobusiness.com/blogs/news/mobile-app-estimate-cpa",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-12",
        profile="subscription_recurring",
        idea="Monthly specialty coffee subscription, single-origin beans by mail.",
        location="Milan, Italy",
        idea_currency="EUR",
        target_field="core.variable_cost_per_unit",
        target_field_short="variable_cost_per_unit",
        is_monetary=True,
        metric_definition=(
            "Variable COGS per active subscriber per month for an Italian specialty "
            "coffee subscription (green-bean + roasting + packaging + shipping)."
        ),
        preferred_range_low=11.0,
        preferred_range_high=32.0,
        unit="EUR per subscriber/month",
        segment_fit="medium",
        golden_note=(
            "Italian specialty coffee subscriptions; COGS includes green beans, "
            "roasting, packaging, shipping; one to two 250g bags/month."
        ),
        sources=[
            "https://coffeestorming.it/prodotto/abbonamento-mensile-coffee-master-choice/",
            "https://www.mirabilia.coffee/prodotti/mirabilia-abbonamento-a-box",
            "https://www.spaziocaffefirenze.it/en/product/annual-subscription-2-4-packs-every-2-months/",
            "https://cafezal.it/products/cafezal-coffee-bags-subscription",
            "https://getwholesalex.com/gross-margin-boutique-wholesale-coffee-roaster/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-13",
        profile="subscription_recurring",
        idea="B2B vertical SaaS for small law firms (case management).",
        location="Singapore",
        idea_currency="SGD",
        target_field="core.opex_marketing_monthly",
        target_field_short="opex_marketing_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly paid-media + content marketing budget for an early-stage B2B "
            "vertical SaaS targeting small law firms in Southeast Asia, in-house team."
        ),
        preferred_range_low=7000.0,
        preferred_range_high=30000.0,
        unit="SGD/month",
        segment_fit="low",
        golden_note=(
            "Early-stage SEA B2B SaaS paid media and content budget; in-house salaries "
            "excluded; USD benchmarks converted to SGD."
        ),
        sources=[
            "https://saastorm.io/blog/b2b-saas-marketing-budget/",
            "https://www.averi.ai/how-to/b2b-saas-content-marketing-budget-how-to-allocate-by-stage",
            "https://www.saashero.net/strategy/allocate-b2b-saas-marketing-budget/",
            "https://gogreymatter.com/blog/marketing-budget-benchmarks-b2b/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-14",
        profile="subscription_recurring",
        idea="Premium coworking-space membership (hot desk + amenities).",
        location="Tokyo, Japan",
        idea_currency="JPY",
        target_field="customer_dynamics.monthly_churn_rate",
        target_field_short="monthly_churn_rate",
        is_monetary=False,
        metric_definition=(
            "Monthly logo churn rate for an individual premium coworking membership "
            "(hot desk) on a month-to-month contract in a major Japanese city, in percent."
        ),
        preferred_range_low=3.0,
        preferred_range_high=8.0,
        unit="%",
        segment_fit="medium",
        golden_note=(
            "Coworking hot-desk benchmark; month-to-month individual memberships "
            "churn above private-office plans."
        ),
        sources=[
            "https://coworkingstatistics.com/average-monthly-churn-rates-of-coworking-spaces-by-number-of-members",
            "https://www.coworks.com/blog/6-subtle-signals-a-coworking-member-will-cancel-and-what-to-do-next",
            "https://www.optixapp.com/blog/coworking-occupancy-vs-member-retention/",
            "https://retentioncheck.com/churn-benchmarks/coworking-spaces",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-15",
        profile="subscription_recurring",
        idea="Consumer photo & video cloud-storage subscription.",
        location="Tel Aviv, Israel",
        idea_currency="ILS",
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly fully-loaded employer cost (gross salary + employer taxes + "
            "benefits) for one senior full-stack engineer in Tel Aviv."
        ),
        preferred_range_low=33000.0,
        preferred_range_high=56000.0,
        unit="ILS/month",
        segment_fit="high",
        golden_note=(
            "Senior Tel Aviv engineer gross pay plus employer pension, severance, "
            "national insurance and benefits."
        ),
        sources=[
            "https://talentup.io/salary/Full%20stack%20developer/Tel%20aviv",
            "https://www.devjobs.co.il/job-details/4328505120",
            "https://www.neto.work/en/employer-cost-israel/",
            "https://www.papayaglobal.com/countrypedia/country/israel/",
            "https://www.oecd.org/en/publications/taxing-wages-2026_3a5169ef-en/full-report/israel_a4edda9d.html",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-16",
        profile="subscription_recurring",
        idea="B2B SaaS email marketing platform for SMBs.",
        location="Warsaw, Poland",
        idea_currency="PLN",
        target_field="core.opex_marketing_monthly",
        target_field_short="opex_marketing_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly paid-media + content marketing budget for an early-stage SMB-focused "
            "B2B email marketing SaaS in Central Europe."
        ),
        preferred_range_low=12000.0,
        preferred_range_high=60000.0,
        unit="PLN/month",
        segment_fit="low",
        golden_note=(
            "Central Europe SMB SaaS budget proxy; paid media plus content only, "
            "excluding marketing payroll."
        ),
        sources=[
            "https://saastorm.io/blog/b2b-saas-marketing-budget/",
            "https://www.saashero.net/strategy/allocate-b2b-saas-marketing-budget/",
            "https://www.averi.ai/how-to/b2b-saas-content-marketing-budget-how-to-allocate-by-stage",
            "https://gogreymatter.com/blog/marketing-budget-benchmarks-b2b/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-17",
        profile="subscription_recurring",
        idea="Audiobook streaming subscription, large catalogue.",
        location="Mumbai, India",
        idea_currency="INR",
        target_field="revenue_streams[0].price_per_unit",
        target_field_short="price_per_unit",
        is_monetary=True,
        metric_definition=(
            "Typical monthly retail price (individual plan, monthly billing) of a "
            "consumer audiobook streaming subscription in India in 2025."
        ),
        preferred_range_low=149.0,
        preferred_range_high=299.0,
        unit="INR/month",
        segment_fit="high",
        golden_note=(
            "India monthly audiobook subscription retail prices; Audible and Kobo "
            "anchor the range."
        ),
        sources=[
            "https://www.audible.in/ep/lto",
            "https://help.audible.in/s/article/identify-unknown-charge?language=en_IN",
            "https://www.kobo.com/in/en/plus",
            "https://support.storytel.com/hc/en-in/articles/15807013709212-Our-subscriptions",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-18",
        profile="subscription_recurring",
        idea="B2B SaaS vertical CRM for independent insurance brokers.",
        location="Zurich, Switzerland",
        idea_currency="CHF",
        target_field="core.opex_salaries_monthly",
        target_field_short="opex_salaries_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly fully-loaded employer cost (gross salary + social charges + "
            "benefits) for one senior product manager in Zurich."
        ),
        preferred_range_low=13000.0,
        preferred_range_high=31500.0,
        unit="CHF/month",
        segment_fit="high",
        golden_note=(
            "Zurich senior PM salary plus Swiss employer social charges, pension and "
            "benefits; broad due tech-company equity variance."
        ),
        sources=[
            "https://www.levels.fyi/t/product-manager/levels/senior/locations/zurich-che",
            "https://www.glassdoor.com/Salaries/zurich-senior-product-manager-salary-SRCH_IL.0%2C6_IM1144_KO7%2C29.htm",
            "https://www.jobs.ch/en/salary/?canton=zh&term=product+manager",
            "https://www.findea.ch/en/faq-fiduciary/social-security-contributions-switzerland-employers",
            "https://fbk-conseils.ch/en/real-cost-employee-switzerland/",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-19",
        profile="subscription_recurring",
        idea="Niche sports-content streaming subscription (e-sports highlights).",
        location="São Paulo, Brazil",
        idea_currency="BRL",
        target_field="customer_dynamics.acquisition_cost_per_customer",
        target_field_short="acquisition_cost_per_customer",
        is_monetary=True,
        metric_definition=(
            "Marketing-only CAC per paying subscriber (paid social + creator deals) "
            "for a Brazilian niche e-sports streaming subscription, monthly plan, "
            "excluding any internal salaried headcount cost."
        ),
        preferred_range_low=80.0,
        preferred_range_high=350.0,
        unit="BRL per paying subscriber",
        segment_fit="low",
        golden_note=(
            "Brazil paid social and creator-deal CAC proxy for niche streaming; "
            "excludes salaried headcount."
        ),
        sources=[
            "https://veeras.com.br/blog/quanto-custa-contratar-influenciador-digital",
            "https://babitonhela.com/blog/cac-ecommerce-benchmarks-por-categoria/",
            "https://metricafacil.com.br/blog/cpi-custo-por-instalacao/",
            "https://adapty.io/blog/customer-acquisition-cost/",
            "https://streamscharts.com/reports/q4-subs-brasil",
        ],
    ),
    PlannerSearchEvalCase(
        id="sub-20",
        profile="subscription_recurring",
        idea="B2C educational content subscription for K-6 children (math + reading).",
        location="Seoul, South Korea",
        idea_currency="KRW",
        target_field="core.opex_rent_utilities_monthly",
        target_field_short="opex_rent_utilities_monthly",
        is_monetary=True,
        metric_definition=(
            "Monthly office rent + utilities for a small (≈12 people) edtech startup "
            "in a non-prime Seoul business district."
        ),
        preferred_range_low=3500000.0,
        preferred_range_high=8000000.0,
        unit="KRW/month",
        segment_fit="high",
        golden_note=(
            "Seoul non-prime small-office proxy; serviced/listed 12-person offices "
            "include utilities or service charges."
        ),
        sources=[
            "https://www.cbre.com/insights/figures/seoul-figures-q3-2025",
            "https://www.instantoffices.com/en/kr/available-office-space/seoul/gwancheol-dong-79044",
            "https://www.office-hub.com/kr/listings/12-person-private-office-14-myeongdong-gil-jung-gu-seoul-04536-a0tQg00000EZZBCIA5",
            "https://www.wework.com/buildings/seoul-square--seoul",
            "https://www.spacesworks.com/en/kr/seoul/seoul/office-space",
        ],
    ),
]

assert len(SUBSCRIPTION_EVAL_CASES) == 20, (
    f"expected 20 subscription cases, got {len(SUBSCRIPTION_EVAL_CASES)}"
)
assert all(c.profile == "subscription_recurring" for c in SUBSCRIPTION_EVAL_CASES), (
    "all subscription cases must have profile='subscription_recurring'"
)
for _c in SUBSCRIPTION_EVAL_CASES:
    assert _c.preferred_range_low < _c.preferred_range_high, (
        f"{_c.id}: low ({_c.preferred_range_low}) must be < high ({_c.preferred_range_high})"
    )
    assert _c.sources, f"{_c.id}: sources must not be empty"


__all__ = ["SUBSCRIPTION_EVAL_CASES"]
