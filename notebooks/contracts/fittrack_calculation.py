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
#     display_name: Python 3.12 (venturescope)
#     language: python
#     name: venturescope
# ---

# %% [markdown]
# # FitTrack — Simple Subscription V1 calculation
#
# A complete `BusinessDocument` example for FitTrack: a mobile home-workout app with
# programs, nutrition plans, and progress tracking. Revenue modeled as a **single
# monthly subscription** ($9.99/mo) targeting the US market.
#
# **Simple Subscription V1 constraints applied here:**
#
# - One revenue stream only (V1 blocks multiple streams).
# - `launch_horizon_months = 4`: four months of build and App Store review before
#   first paying subscriber.
# - `units_per_month_initial = 0`: required when `launch_horizon_months > 0` (no
#   ambiguity about whether initial subscribers are 'today' or 'at launch').
# - Growth via paid acquisition only: `new_paid = marketing_spend / CAC`.
# - Survival-first summary: `minimum_capital_required`, `funding_gap_to_break_even`,
#   `target_buffer_capital`, `cash_out_month`.
#

# %%
from __future__ import annotations

from pydantic import BaseModel
import pandas as pd
from IPython.display import display

from venturescope.calculators.subscription_recurring import calculate_subscription_recurring
from venturescope.contracts import (
    AtomicParameter,
    BusinessDocument,
    CoreSchema,
    CustomerDynamics,
    Parameter,
    ParameterAggregation,
    ParameterComponent,
    ParameterStatus,
    RevenueStream,
    SourceType,
)

print("imports OK")


# %%
def scalar_param(
    value,
    *,
    unit: str | None = None,
    currency: str | None = None,
    confidence: float = 0.85,
    source_ref: str = "founder planning estimate",
    valid_range: tuple[float, float] | None = None,
):
    return Parameter(
        value=value,
        unit=unit,
        currency=currency,
        status=ParameterStatus.FOUND,
        source=SourceType.USER,
        source_ref=source_ref,
        confidence=confidence,
        valid_range=valid_range,
    )


def money_component(
    key: str,
    label: str,
    value: float,
    *,
    category: str,
    unit: str,
    currency: str = "USD",
    confidence: float = 0.85,
    source_ref: str = "founder planning estimate",
    notes: str | None = None,
) -> ParameterComponent:
    return ParameterComponent(
        key=key,
        label=AtomicParameter[str](
            value=label,
            status=ParameterStatus.FOUND,
            source=SourceType.USER,
            confidence=confidence,
        ),
        category=AtomicParameter[str](
            value=category,
            status=ParameterStatus.FOUND,
            source=SourceType.USER,
            confidence=confidence,
        ),
        value=AtomicParameter[float](
            value=value,
            unit=unit,
            currency=currency,
            status=ParameterStatus.FOUND,
            source=SourceType.USER,
            source_ref=source_ref,
            confidence=confidence,
        ),
        notes=notes,
    )


def money_component_param(
    components: list[ParameterComponent],
    *,
    unit: str,
    currency: str = "USD",
    confidence: float = 0.85,
    source_ref: str = "component-level founder planning estimate",
    valid_range: tuple[float, float] | None = None,
) -> Parameter[float]:
    total = sum(component.value.value or 0.0 for component in components)
    return Parameter[float](
        value=total,
        unit=unit,
        currency=currency,
        status=ParameterStatus.FOUND,
        source=SourceType.USER,
        source_ref=source_ref,
        confidence=confidence,
        valid_range=valid_range,
        aggregation=ParameterAggregation.SUM,
        components_aggregation_valid=True,
        components=components,
    )


def iter_parameters(prefix: str, value):
    if isinstance(value, Parameter):
        yield prefix, value
        return
    if isinstance(value, BaseModel):
        for name in value.model_fields:
            yield from iter_parameters(f"{prefix}.{name}" if prefix else name, getattr(value, name))
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from iter_parameters(f"{prefix}[{index}]", item)


def fmt_money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:,.0f}"


# %%
capex = money_component_param(
    [
        money_component("video_production", "Стартовая библиотека видео-тренировок (60 сессий, freelance-тренеры + съёмка)", 6_000, category="content", unit="money"),
        money_component("brand_site", "Брендинг, landing page, app store assets", 1_200, category="go-to-market", unit="money"),
        money_component("legal_setup", "Регистрация компании, ToS, privacy policy", 1_500, category="legal", unit="money"),
        money_component("devices", "Тестовые девайсы (iPhone, Android) + camera kit", 2_300, category="equipment", unit="money"),
        money_component("app_store_setup", "Apple Developer + Google Play accounts, certificates", 200, category="infra", unit="money"),
    ],
    unit="money",
    confidence=0.85,
    valid_range=(8_000, 15_000),
)

opex_salaries = money_component_param(
    [
        money_component("founder", "Founder (product + разработка, минимальный draw)", 1_000, category="payroll", unit="money/month"),
        # money_component("content_manager", "Fitness-контент-менеджер (part-time)", 1_500, category="payroll", unit="money/month"),
        # money_component("freelance_trainers", "Freelance-тренеры для новых программ (по факту)", 1_200, category="payroll", unit="money/month"),
    ],
    unit="money/month",
    confidence=0.78,
    valid_range=(800, 4000),
)

opex_rent_utilities = money_component_param(
    [
        money_component("home_office", "Домашний офис (часть аренды/коммуналки)", 200, category="workspace", unit="money/month"),
        money_component("internet_mobile", "Интернет и мобильная связь", 80, category="utilities", unit="money/month"),
    ],
    unit="money/month",
    confidence=0.90,
)

opex_software = money_component_param(
    [
        money_component("cloud_backend", "Cloud backend (Firebase/Supabase) + database", 180, category="infra", unit="money/month"),
        money_component("video_cdn", "Video CDN и storage (Mux/Cloudflare Stream)", 450, category="infra", unit="money/month"),
        money_component("analytics_crm", "Analytics (Amplitude), email (Customer.io)", 220, category="software", unit="money/month"),
        money_component("dev_tools", "GitHub, Sentry, design tools", 90, category="software", unit="money/month"),
    ],
    unit="money/month",
    confidence=0.82,
    valid_range=(700, 1_400),
)

opex_marketing = money_component_param(
    [
        money_component("meta_ads", "Meta ads (Facebook/Instagram)", 2_500, category="paid acquisition", unit="money/month"),
        money_component("tiktok_ads", "TikTok ads", 1_500, category="paid acquisition", unit="money/month"),
        money_component("influencer_seeding", "Инфлюэнсер-посевы (микро-инфлюэнсеры)", 800, category="influencer", unit="money/month"),
        money_component("aso", "ASO-инструменты (AppTweak/Sensor Tower)", 200, category="software", unit="money/month"),
    ],
    unit="money/month",
    confidence=0.70,
    valid_range=(3_000, 7_000),
)

opex_other = money_component_param(
    [
        money_component("accounting", "Бухгалтерия", 200, category="admin", unit="money/month"),
        money_component("payments_admin", "Stripe/payment fees admin", 80, category="admin", unit="money/month"),
        money_component("insurance", "Страховка (E&O для fitness-контента)", 150, category="legal", unit="money/month"),
    ],
    unit="money/month",
    confidence=0.85,
)

document = BusinessDocument(
    active_profile_name="subscription_recurring",
    domain_profile_name="subscription_recurring",
    core=CoreSchema(
        region=scalar_param("US", confidence=0.85),
        currency=scalar_param("USD", confidence=1.0),
        # 4 months of build + App Store review before first paying subscriber.
        launch_horizon_months=scalar_param(4, unit="month", confidence=0.85),
        team_size=scalar_param(2, unit="FTE", confidence=0.90),
        avg_salary_monthly=scalar_param(1_750, unit="money/month/FTE", currency="USD", confidence=0.80),
        founding_capital=scalar_param(50_000, unit="money", currency="USD", confidence=0.90, valid_range=(40_000, 70_000)),
        target_runway_months=scalar_param(12, unit="month", confidence=0.85),
        capex_initial=capex,
        opex_salaries_monthly=opex_salaries,
        opex_rent_utilities_monthly=opex_rent_utilities,
        opex_software_tools_monthly=opex_software,
        opex_marketing_monthly=opex_marketing,
        opex_other_monthly=opex_other,
        effective_tax_rate=scalar_param(0.21, unit="fraction", confidence=0.80, valid_range=(0.15, 0.27)),
    ),
    revenue_streams=[
        RevenueStream(
            name=scalar_param("Monthly subscription", confidence=0.95),
            unit_name=scalar_param("active monthly subscriber", confidence=0.95),
            price_per_unit=scalar_param(9.99, unit="money/month", currency="USD", confidence=0.92, valid_range=(7.99, 12.99)),
            # V1 requires 0 when launch_horizon_months > 0 (avoids ambiguity).
            units_per_month_initial=scalar_param(0.0, unit="active subscribers", confidence=1.0),
            # V1 flat organic adds per month; 0 = pure paid acquisition.
            organic_new_subscribers_per_month=scalar_param(0.0, unit="subscribers/month", confidence=0.90),
            variable_cost_per_unit=scalar_param(3.30, unit="money/subscriber/month", currency="USD", confidence=0.85, valid_range=(2.80, 4.20)),
        ),
    ],
    customer_dynamics=CustomerDynamics(
        acquisition_cost_per_customer=scalar_param(28.0, unit="money/subscriber", currency="USD", confidence=0.65, valid_range=(18.0, 45.0)),
        monthly_retention_rate=scalar_param(0.92, unit="fraction", confidence=0.70, valid_range=(0.85, 0.95)),
        monthly_churn_rate=scalar_param(0.08, unit="fraction", confidence=0.70, valid_range=(0.05, 0.15)),
        avg_customer_lifetime_months=scalar_param(12.5, unit="month", confidence=0.65, valid_range=(7.0, 20.0)),
    ),
)

# Steady-state subs = marketing / (CAC × churn) = 5_000 / (28 × 0.08) ≈ 2_232
print(f"Completeness before calculation: {document.completeness():.1%}")
print(f"Initial CAPEX: {fmt_money(document.core.capex_initial.value)}")
print(f"Monthly OPEX:  {fmt_money(sum(p.value for p in [opex_salaries, opex_rent_utilities, opex_software, opex_marketing, opex_other]))}")
print(f"Steady-state subscribers ≈ {5_000 / (28.0 * 0.08):,.0f}  (once launched after 4-month pre-launch horizon)")


# %%
# V1: growth_pattern and growth_rate_monthly remain in contract but are not set.
expected_missing_paths = {
    "revenue_streams[0].growth_rate_monthly",
    "revenue_streams[0].growth_pattern",
}

input_parameters = [
    (path, param)
    for path, param in iter_parameters("", document)
    if not path.startswith("computed")
]
missing = [
    {"path": path, "status": param.status.value, "value": param.value}
    for path, param in input_parameters
    if (param.status == ParameterStatus.MISSING or param.value is None)
    and path not in expected_missing_paths
]

component_paths = {
    "core.capex_initial": document.core.capex_initial,
    "core.opex_salaries_monthly": document.core.opex_salaries_monthly,
    "core.opex_rent_utilities_monthly": document.core.opex_rent_utilities_monthly,
    "core.opex_software_tools_monthly": document.core.opex_software_tools_monthly,
    "core.opex_marketing_monthly": document.core.opex_marketing_monthly,
    "core.opex_other_monthly": document.core.opex_other_monthly,
}
component_rows = []
component_issues = []
for path, param in component_paths.items():
    component_sum = sum(component.value.value or 0.0 for component in param.components)
    if round(component_sum, 2) != round(param.value or 0.0, 2):
        component_issues.append((path, param.value, component_sum))
    if param.components_aggregation_valid is not True:
        component_issues.append((path, "aggregation flag", param.components_aggregation_valid))
    for component in param.components:
        component_rows.append(
            {
                "aggregate": path.replace("core.", ""),
                "component": component.label.value,
                "category": component.category.value,
                "value": component.value.value,
                "currency": component.value.currency,
            }
        )

assert not missing, missing
assert not component_issues, component_issues

print(f"Input parameters checked: {len(input_parameters)}")
print(f"Expected optional/deprecated fields skipped: {sorted(expected_missing_paths)}")
print("Component aggregates verified")
display(pd.DataFrame(component_rows))


# %%
result_doc = calculate_subscription_recurring(
    document,
    projection_months=24,
    monte_carlo_runs=500,
    random_seed=42,
)

sr = result_doc.computed.subscription_recurring
assert sr.status.value == "SUCCESS", sr.errors
s = sr.summary

def value_or_status(param, fmt="{}", suffix=""):
    if param.value is None:
        return param.status.value
    return fmt.format(param.value) + suffix

print(f"Status:      {sr.status.value}")
print(f"Calculator:  {sr.calculation_context.calculator_version}")
print(f"schema_revision: {result_doc.schema_revision} (was {document.schema_revision})")
print(f"Completeness after calculation: {result_doc.completeness():.1%}")

pd.DataFrame(
    [
        # ── Unit economics ──────────────────────────────────────────────
        ("Gross margin %",             value_or_status(s.gross_margin_pct,          "{:.1%}"),         ""),
        ("LTV",                        value_or_status(s.ltv,                        "${:,.0f}"),       "USD/subscriber"),
        ("LTV:CAC",                    value_or_status(s.ltv_to_cac_ratio,           "{:.1f}", "x"),   ""),
        ("CAC payback",                value_or_status(s.cac_payback_months,         "{:.1f}", " mo"), ""),
        # ── Growth ──────────────────────────────────────────────────────
        ("Ending subscribers",         value_or_status(s.ending_subscribers,         "{:.0f}"),        "subscribers"),
        ("Ending MRR",                 value_or_status(s.ending_mrr,                 "${:,.0f}"),       "USD/month"),
        # ── Cash survival (V1 primary metrics) ──────────────────────────
        ("Break-even month",           value_or_status(s.break_even_month,           "{:.0f}"),         "month from today"),
        ("Cash-out month",             value_or_status(s.cash_out_month,             "{:.0f}"),         "month from today"),
        ("Runway",                     value_or_status(s.runway_months,              "{:.1f}"),         "months"),
        ("Ending cash",                value_or_status(s.ending_cash,                "${:,.0f}"),       "USD"),
        ("Min capital required",       value_or_status(s.minimum_capital_required,   "${:,.0f}"),       "USD starting capital"),
        ("Funding gap to break-even",  value_or_status(s.funding_gap_to_break_even,  "${:,.0f}"),       "USD additional"),
        ("Target buffer capital",      value_or_status(s.target_buffer_capital,      "${:,.0f}"),       "USD (min + 3mo OPEX)"),
        ("Median burn multiple",       value_or_status(s.median_burn_multiple,       "{:.2f}"),         "ratio"),
    ],
    columns=["metric", "value", "unit"],
)


# %%
monthly = pd.DataFrame([row.model_dump() for row in sr.monthly_rows])
launch_horizon = document.core.launch_horizon_months.value or 0

# Show first 10 rows: 4 pre-launch + 6 operating
pd.DataFrame(
    [
        {
            "mo": row.month,
            "phase": "pre-launch" if row.month <= launch_horizon else "operating",
            "seats": round(row.subscribers_end),
            "new_paid": round(row.new_paid, 1),
            "churned": round(row.churned, 1),
            "mrr": fmt_money(row.mrr_end),
            "net_flow": fmt_money(row.net_cash_flow),
            "cash_bal": fmt_money(row.cash_balance),
        }
        for row in sr.monthly_rows[:10]
    ]
)


# %%
def tornado_table(metric: str, n: int = 8) -> pd.DataFrame:
    rows = [
        {
            "input": (
                row.input_path
                .replace("revenue_streams[0].", "rs.")
                .replace("customer_dynamics.", "cd.")
                .replace("core.", "")
            ),
            "base":  int(row.base_value)        if row.base_value        is not None else None,
            "low":   int(row.low_metric_value)  if row.low_metric_value  is not None else None,
            "high":  int(row.high_metric_value) if row.high_metric_value is not None else None,
            "delta": int(row.delta_abs)         if row.delta_abs         is not None else None,
            "range": row.range_source.value,
        }
        for row in sr.tornado
        if row.metric_name == metric
    ][:n]
    return pd.DataFrame(rows)

print("Tornado — top inputs by minimum_capital_required impact  (V1 primary survival metric)")
display(tornado_table("minimum_capital_required"))

print("\nTornado — top inputs by ending_cash impact")
display(tornado_table("ending_cash"))

mc = sr.monte_carlo
print(f"\nMonte Carlo: {mc.runs} runs, seed={mc.random_seed}, horizon={sr.calculation_context.projection_months} mo")
print(f"Parameters varied: {mc.parameters_varied}")
print(f"P(cash-out within horizon):      {mc.probability_cashout_within_projection:.1%}")
if mc.probability_cashout_before_target is not None:
    print(f"P(cash-out before target runway): {mc.probability_cashout_before_target:.1%}")
print(f"P(break-even before cash-out):   {mc.probability_break_even_before_cashout:.1%}")

display(
    pd.DataFrame(
        [
            {
                "metric": metric.metric_name,
                "p05":    round(metric.p05)  if metric.p05  is not None else None,
                "p50":    round(metric.p50)  if metric.p50  is not None else None,
                "p95":    round(metric.p95)  if metric.p95  is not None else None,
                "mean":   round(metric.mean) if metric.mean is not None else None,
            }
            for metric in mc.metrics
        ]
    )
)


# %% [markdown]
# ## Charts
#
# These cells reuse the charting pattern from `contracts_demo.ipynb`: the calculator output is already normalized into `monthly_rows`, `tornado`, and `monte_carlo` structures.

# %%
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
C_BLUE, C_RED, C_GREEN, C_ORANGE = "#4878CF", "#D65F5F", "#56A23A", "#E8892A"
fmt_usd = mtick.FuncFormatter(lambda value, _: f"${value:,.0f}")

be_mo        = s.break_even_month.value
cash_out_mo  = s.cash_out_month.value
runway_mo    = s.runway_months.value
launch_horizon = document.core.launch_horizon_months.value or 0

runway_label = f"{runway_mo:.1f} months" if runway_mo is not None else s.runway_months.status.value
print(f"launch horizon: {launch_horizon} mo | break-even: mo {be_mo} | cash-out: mo {cash_out_mo} | runway: {runway_label}")


# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 7))
ax_cash, ax_mrr, ax_seats, ax_flow = axes.flatten()

sns.lineplot(data=monthly, x="month", y="cash_balance", ax=ax_cash, color=C_BLUE, marker="o")
ax_cash.axhline(0, color=C_RED, linestyle="--", linewidth=1)
if launch_horizon > 0:
    ax_cash.axvline(launch_horizon + 0.5, color=C_ORANGE, linestyle="--", linewidth=1.5, label=f"launch (mo {launch_horizon})")
if be_mo is not None:
    ax_cash.axvline(be_mo, color=C_GREEN, linestyle=":", linewidth=1.5, label=f"break-even (mo {be_mo})")
if cash_out_mo is not None:
    ax_cash.axvline(cash_out_mo, color=C_RED, linestyle=":", linewidth=1.5, label=f"cash-out (mo {cash_out_mo})")
ax_cash.set_title("Cash balance")
ax_cash.set_xlabel("Month")
ax_cash.set_ylabel("USD")
ax_cash.yaxis.set_major_formatter(fmt_usd)
ax_cash.legend(loc="best", fontsize=9)

sns.lineplot(data=monthly, x="month", y="mrr_end", ax=ax_mrr, color=C_GREEN, marker="o")
if launch_horizon > 0:
    ax_mrr.axvline(launch_horizon + 0.5, color=C_ORANGE, linestyle="--", linewidth=1.5)
ax_mrr.set_title("MRR")
ax_mrr.set_xlabel("Month")
ax_mrr.set_ylabel("USD/month")
ax_mrr.yaxis.set_major_formatter(fmt_usd)

sns.lineplot(data=monthly, x="month", y="subscribers_end", ax=ax_seats, color=C_BLUE, marker="o")
if launch_horizon > 0:
    ax_seats.axvline(launch_horizon + 0.5, color=C_ORANGE, linestyle="--", linewidth=1.5)
ax_seats.set_title("Subscribers")
ax_seats.set_xlabel("Month")
ax_seats.set_ylabel("Subscribers")

colors = [C_GREEN if value >= 0 else C_RED for value in monthly["net_cash_flow"]]
ax_flow.bar(monthly["month"], monthly["net_cash_flow"], color=colors, alpha=0.75)
ax_flow.axhline(0, color="black", linewidth=0.8)
if launch_horizon > 0:
    ax_flow.axvline(launch_horizon + 0.5, color=C_ORANGE, linestyle="--", linewidth=1.5)
ax_flow.set_title("Net cash flow")
ax_flow.set_xlabel("Month")
ax_flow.set_ylabel("USD")
ax_flow.yaxis.set_major_formatter(fmt_usd)

fig.tight_layout()


# %%
tornado_df = tornado_table("ending_cash").dropna(subset=["delta"]).sort_values("delta")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, metric in zip(axes, ["minimum_capital_required", "ending_cash"]):
    df = tornado_table(metric).dropna(subset=["delta"]).sort_values("delta")
    ax.barh(df["input"], df["delta"], color=C_BLUE, alpha=0.75)
    ax.set_title(f"Tornado: {metric}")
    ax.set_xlabel("Absolute impact")
    if metric in ("minimum_capital_required", "ending_cash"):
        ax.xaxis.set_major_formatter(fmt_usd)

fig.tight_layout()


# %%
mc_df = pd.DataFrame(
    [
        {
            "metric": metric.metric_name,
            "p05": metric.p05,
            "p50": metric.p50,
            "p95": metric.p95,
            "mean": metric.mean,
        }
        for metric in mc.metrics
        if metric.p05 is not None and metric.p95 is not None
    ]
)

metric_labels = {
    "ending_cash": "Ending cash",
    "runway_months": "Runway",
    "break_even_month": "Break-even month",
    "minimum_capital_required": "Minimum capital required",
    "ltv_to_cac_ratio": "LTV:CAC",
}
money_metrics = {"ending_cash", "minimum_capital_required"}

def fmt_mc_value(metric: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    if metric in money_metrics:
        return f"${value:,.0f}"
    if metric in {"runway_months", "break_even_month"}:
        return f"{value:.1f} mo"
    if metric == "ltv_to_cac_ratio":
        return f"{value:.2f}x"
    return f"{value:,.1f}"

def range_position(row: pd.Series, value: float | None) -> float | None:
    if value is None or row["p95"] == row["p05"]:
        return None
    position = 5 + 90 * ((value - row["p05"]) / (row["p95"] - row["p05"]))
    return max(5, min(95, position))

mc_plot = mc_df.copy()
mc_plot["label"] = mc_plot["metric"].map(metric_labels).fillna(mc_plot["metric"])
mc_plot["p50_pos"] = mc_plot.apply(lambda row: range_position(row, row["p50"]), axis=1)
mc_plot["mean_pos"] = mc_plot.apply(lambda row: range_position(row, row["mean"]), axis=1)
mc_plot = mc_plot.iloc[::-1].reset_index(drop=True)

fig, ax = plt.subplots(figsize=(13, 0.85 * len(mc_plot) + 2.5))
fig.patch.set_facecolor("#FAFAF7")
ax.set_facecolor("#FAFAF7")

for idx, row in mc_plot.iterrows():
    ax.hlines(idx, 5, 95, color="#A8C5DA", linewidth=16, alpha=0.45, zorder=1)
    ax.scatter(5, idx, color=C_BLUE, s=72, zorder=3)
    ax.scatter(95, idx, color=C_BLUE, s=72, zorder=3)
    if row["p50_pos"] is not None:
        ax.scatter(row["p50_pos"], idx, color="#1F4E79", s=140, zorder=4, label="P50" if idx == 0 else None)
    if row["mean_pos"] is not None:
        ax.scatter(row["mean_pos"], idx, color=C_ORANGE, marker="D", s=92, zorder=4, label="Mean" if idx == 0 else None)

    ax.text(2, idx, row["label"], ha="right", va="center", fontsize=11, fontweight="bold", color="#243447")
    ax.text(5, idx + 0.27, fmt_mc_value(row["metric"], row["p05"]), ha="center", va="bottom", fontsize=9, color="#3B4A5A")
    ax.text(95, idx + 0.27, fmt_mc_value(row["metric"], row["p95"]), ha="center", va="bottom", fontsize=9, color="#3B4A5A")
    if row["p50_pos"] is not None:
        ax.text(row["p50_pos"], idx - 0.32, fmt_mc_value(row["metric"], row["p50"]), ha="center", va="top", fontsize=9, color="#1F4E79")

ax.set_xlim(-18, 105)
ax.set_ylim(-0.8, len(mc_plot) - 0.2)
ax.set_yticks([])
ax.set_xticks([5, 50, 95])
ax.set_xticklabels(["P05", "distribution range", "P95"])
ax.tick_params(axis="x", length=0, colors="#5A6673")
for spine in ax.spines.values():
    spine.set_visible(False)
ax.grid(axis="x", color="#E2E2DC", linewidth=1, alpha=0.8)
ax.set_title(
    f"Monte Carlo risk ranges ({mc.runs:,} runs, seed={mc.random_seed})",
    loc="left",
    fontsize=15,
    fontweight="bold",
    color="#1E2B36",
)
ax.text(
    0,
    1.02,
    "P05-P95 interval per metric; P50 shown as a blue dot, mean as an orange diamond.",
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=10,
    color="#5A6673",
)
ax.legend(loc="lower right", frameon=False, ncol=2)
fig.tight_layout()


# %%

# %%

# %%
