"""Interactive Streamlit calculator for the subscription / recurring profile."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from scipy.optimize import brentq

DEFAULT_PARAMS: dict[str, float] = {
    "price_per_unit": 12.0,
    "units_per_month_initial": 0.0,
    "variable_cost_per_unit": 1.5,
    "growth_rate_monthly": 0.05,
    "monthly_churn_rate": 0.04,
    "acquisition_cost_per_customer": 35.0,
    "opex_salaries_monthly": 3000.0,
    "opex_rent_utilities_monthly": 300.0,
    "opex_software_tools_monthly": 150.0,
    "opex_marketing_monthly": 500.0,
    "opex_other_monthly": 100.0,
    "founding_capital": 10000.0,
    "target_runway_months": 18,
    "effective_tax_rate": 0.20,
}

SANITY: dict[str, tuple[float, float]] = {
    "gross_margin_implied": (0.65, 0.90),
    "monthly_churn_rate": (0.01, 0.08),
    "ltv_to_cac_ratio": (3.0, 10.0),
}

FACTOR_LABELS = {
    "monthly_churn_rate": "Monthly churn",
    "price_per_unit": "Price",
    "acquisition_cost_per_customer": "CAC",
    "units_per_month_initial": "Starting subscribers",
    "opex_salaries_monthly": "Salaries",
    "growth_rate_monthly": "Organic growth",
    "opex_marketing_monthly": "Marketing budget",
    "variable_cost_per_unit": "Variable cost / subscriber",
}

CURRENCY = "EUR"

INPUT_SPECS: list[dict[str, Any]] = [
    {
        "key": "price_per_unit",
        "group": "Revenue",
        "label": "Recurring payment",
        "unit": "EUR / subscriber / month",
        "scale": 1.0,
        "min": 0.0,
        "description": "Monthly subscription price paid by one subscriber.",
    },
    {
        "key": "units_per_month_initial",
        "group": "Revenue",
        "label": "Starting subscribers",
        "unit": "subscribers",
        "scale": 1.0,
        "min": 0.0,
        "description": "Paid subscribers at the start of month 1.",
    },
    {
        "key": "variable_cost_per_unit",
        "group": "Revenue",
        "label": "Variable cost",
        "unit": "EUR / subscriber / month",
        "scale": 1.0,
        "min": 0.0,
        "description": "Payment fees, infra, API cost, support cost per active subscriber.",
    },
    {
        "key": "growth_rate_monthly",
        "group": "Revenue",
        "label": "Organic growth",
        "unit": "% / month",
        "scale": 100.0,
        "min": 0.0,
        "description": "Monthly organic growth on the existing subscriber base.",
    },
    {
        "key": "monthly_churn_rate",
        "group": "Customer dynamics",
        "label": "Monthly churn",
        "unit": "% / month",
        "scale": 100.0,
        "min": 0.0,
        "description": "Share of subscribers who cancel each month.",
    },
    {
        "key": "acquisition_cost_per_customer",
        "group": "Customer dynamics",
        "label": "CAC",
        "unit": "EUR / new subscriber",
        "scale": 1.0,
        "min": 0.0,
        "description": "Average paid acquisition cost for one new subscriber.",
    },
    {
        "key": "opex_salaries_monthly",
        "group": "Monthly OPEX",
        "label": "Salaries",
        "unit": "EUR / month",
        "scale": 1.0,
        "min": 0.0,
        "description": "Monthly payroll or founder compensation included in costs.",
    },
    {
        "key": "opex_rent_utilities_monthly",
        "group": "Monthly OPEX",
        "label": "Rent and utilities",
        "unit": "EUR / month",
        "scale": 1.0,
        "min": 0.0,
        "description": "Office, coworking, hosting overhead, utilities.",
    },
    {
        "key": "opex_software_tools_monthly",
        "group": "Monthly OPEX",
        "label": "Software tools",
        "unit": "EUR / month",
        "scale": 1.0,
        "min": 0.0,
        "description": "SaaS tools, monitoring, development subscriptions.",
    },
    {
        "key": "opex_marketing_monthly",
        "group": "Monthly OPEX",
        "label": "Marketing",
        "unit": "EUR / month",
        "scale": 1.0,
        "min": 0.0,
        "description": "Monthly paid marketing budget. Drives paid subscribers as marketing / CAC.",
    },
    {
        "key": "opex_other_monthly",
        "group": "Monthly OPEX",
        "label": "Other OPEX",
        "unit": "EUR / month",
        "scale": 1.0,
        "min": 0.0,
        "description": "Legal, accounting, admin, miscellaneous monthly costs.",
    },
    {
        "key": "founding_capital",
        "group": "Capital",
        "label": "Starting cash",
        "unit": "EUR",
        "scale": 1.0,
        "min": 0.0,
        "description": "Cash available before month 1.",
    },
    {
        "key": "target_runway_months",
        "group": "Capital",
        "label": "Projection horizon",
        "unit": "months",
        "scale": 1.0,
        "min": 1.0,
        "description": "How many months to simulate.",
    },
    {
        "key": "effective_tax_rate",
        "group": "Capital",
        "label": "Effective tax rate",
        "unit": "%",
        "scale": 100.0,
        "min": 0.0,
        "description": "Tax applied only when monthly gross profit is positive.",
    },
]

INPUT_ORDER = [spec["key"] for spec in INPUT_SPECS]


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, #ffffff 0%, #f7faf8 100%);
            border: 1px solid #dfe8e1;
            border-radius: 8px;
            padding: 0.8rem 0.9rem;
            min-height: 104px;
            box-shadow: 0 1px 2px rgba(18, 38, 32, 0.04);
        }
        div[data-testid="stMetricValue"] {
            color: #163832;
            font-size: 1.55rem;
            line-height: 1.2;
        }
        div[data-testid="stMetricLabel"] {
            color: #51645f;
            font-weight: 650;
        }
        .vs-panel {
            border: 1px solid #dfe8e1;
            border-radius: 8px;
            padding: 1rem;
            background: #ffffff;
        }
        .vs-status-ok {
            color: #136f47;
            font-weight: 700;
        }
        .vs-status-warn {
            color: #a45215;
            font-weight: 700;
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def eur(value: float | int | None, digits: int = 0) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"EUR {float(value):,.{digits}f}"


def number(value: float | int | None, digits: int = 0) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):,.{digits}f}"


def pct(value: float | int | None, digits: int = 1) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):.{digits}%}"


def fixed_cost(params: dict[str, Any]) -> float:
    return float(
        params["opex_salaries_monthly"]
        + params["opex_rent_utilities_monthly"]
        + params["opex_software_tools_monthly"]
        + params["opex_marketing_monthly"]
        + params["opex_other_monthly"]
    )


def unit_economics(params: dict[str, Any]) -> dict[str, float]:
    price = float(params["price_per_unit"])
    var_cost = float(params["variable_cost_per_unit"])
    churn = float(params["monthly_churn_rate"])
    cac = float(params["acquisition_cost_per_customer"])

    gross_margin_per_unit = price - var_cost
    gross_margin_pct = gross_margin_per_unit / price if price > 0 else 0.0
    ltv = gross_margin_per_unit / churn if churn > 0 else float("inf")
    ltv_to_cac = ltv / cac if cac > 0 else float("inf")
    cac_payback_months = cac / gross_margin_per_unit if gross_margin_per_unit > 0 else float("inf")

    return {
        "price_per_unit_eur": price,
        "variable_cost_per_unit_eur": var_cost,
        "gross_margin_per_unit_eur": gross_margin_per_unit,
        "gross_margin_pct": gross_margin_pct,
        "monthly_churn_rate": churn,
        "avg_lifetime_months": 1 / churn if churn > 0 else float("inf"),
        "ltv_eur": ltv,
        "cac_eur": cac,
        "ltv_to_cac_ratio": ltv_to_cac,
        "cac_payback_months": cac_payback_months,
    }


def simulate(params: dict[str, Any], months: int) -> pd.DataFrame:
    price = float(params["price_per_unit"])
    var_cost = float(params["variable_cost_per_unit"])
    churn = float(params["monthly_churn_rate"])
    cac = float(params["acquisition_cost_per_customer"])
    growth_rate = float(params["growth_rate_monthly"])
    marketing_budget = float(params["opex_marketing_monthly"])
    tax_rate = float(params["effective_tax_rate"])

    subs = float(params["units_per_month_initial"])
    cash = float(params["founding_capital"])
    fixed = fixed_cost(params)

    rows: list[dict[str, float]] = []
    for month in range(1, months + 1):
        new_paid = marketing_budget / cac if cac > 0 else 0.0
        new_organic = subs * growth_rate
        new_subs = new_paid + new_organic
        churned = subs * churn

        subs_next = max(0.0, subs - churned + new_subs)
        avg_subs = 0.5 * (subs + subs_next)

        revenue = avg_subs * price
        var_costs = avg_subs * var_cost
        gross_profit = revenue - var_costs - fixed
        tax = max(0.0, gross_profit) * tax_rate
        net_profit = gross_profit - tax
        cash += net_profit

        rows.append(
            {
                "month": float(month),
                "subscribers": subs_next,
                "new_paid": new_paid,
                "new_organic": new_organic,
                "churned": churned,
                "net_adds": new_subs - churned,
                "mrr_eur": subs_next * price,
                "revenue_eur": revenue,
                "variable_cost_eur": var_costs,
                "fixed_cost_eur": fixed,
                "total_cost_eur": var_costs + fixed,
                "gross_profit_eur": gross_profit,
                "tax_eur": tax,
                "net_profit_eur": net_profit,
                "cash_balance_eur": cash,
            }
        )
        subs = subs_next

    return pd.DataFrame(rows)


def computed_metrics(df: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    economics = unit_economics(params)

    break_even_hits = df.loc[df["net_profit_eur"] > 0, "month"]
    break_even_month = int(break_even_hits.iloc[0]) if not break_even_hits.empty else None

    founding_capital = float(params["founding_capital"])
    payback_hits = df.loc[df["cash_balance_eur"] >= founding_capital, "month"]
    payback_period_months = int(payback_hits.iloc[0]) if not payback_hits.empty else None

    burn_m1 = -float(df["net_profit_eur"].iloc[0])
    runway_months = round(founding_capital / burn_m1, 1) if burn_m1 > 0 else float("inf")

    return {
        "ltv_eur": round(economics["ltv_eur"], 2),
        "ltv_to_cac_ratio": round(economics["ltv_to_cac_ratio"], 2),
        "cac_payback_months": round(economics["cac_payback_months"], 1),
        "break_even_month": break_even_month,
        "payback_period_months": payback_period_months,
        "runway_months": runway_months,
        "subscribers_end": round(float(df["subscribers"].iloc[-1]), 1),
        "mrr_end_eur": round(float(df["mrr_eur"].iloc[-1]), 2),
        "cash_end_eur": round(float(df["cash_balance_eur"].iloc[-1]), 2),
        "monthly_revenue_projection": df["revenue_eur"].round(2).tolist(),
        "monthly_costs_projection": df["total_cost_eur"].round(2).tolist(),
        "monthly_net_cash_projection": df["cash_balance_eur"].round(2).tolist(),
    }


def run_with_override(base: dict[str, Any], key: str, val: float, months: int) -> pd.DataFrame:
    params = copy.deepcopy(base)
    params[key] = val
    return simulate(params, months=months)


def break_even_month(df: pd.DataFrame) -> float:
    hit = df.loc[df["net_profit_eur"] > 0, "month"]
    return float(hit.iloc[0]) if not hit.empty else float(len(df) + 1)


def sensitivity_tornado(base_params: dict[str, Any], months: int) -> pd.DataFrame:
    base_df = simulate(base_params, months=months)
    base_end = float(base_df["cash_balance_eur"].iloc[-1])
    factors = [
        ("monthly_churn_rate", 0.70, 1.30),
        ("price_per_unit", 0.70, 1.30),
        ("acquisition_cost_per_customer", 0.70, 1.30),
        ("units_per_month_initial", 0.50, 1.50),
        ("opex_salaries_monthly", 0.70, 1.30),
        ("growth_rate_monthly", 0.50, 1.50),
    ]

    rows = []
    for key, lo_m, hi_m in factors:
        base_val = float(base_params[key])
        end_low = float(
            run_with_override(base_params, key, base_val * lo_m, months)["cash_balance_eur"].iloc[
                -1
            ]
        )
        end_high = float(
            run_with_override(base_params, key, base_val * hi_m, months)["cash_balance_eur"].iloc[
                -1
            ]
        )
        rows.append(
            {
                "factor": FACTOR_LABELS[key],
                "delta_low": end_low - base_end,
                "delta_high": end_high - base_end,
                "low_multiplier": lo_m,
                "high_multiplier": hi_m,
            }
        )

    result = pd.DataFrame(rows)
    result["swing"] = result[["delta_low", "delta_high"]].abs().max(axis=1)
    return result.sort_values("swing", ascending=True).drop(columns=["swing"])


def breakeven_sensitivity(base_params: dict[str, Any], base_months: int) -> pd.DataFrame:
    sens_months = base_months * 3
    base_df = simulate(base_params, months=sens_months)
    base_be = break_even_month(base_df)
    factors = [
        ("Price", "price_per_unit", 0.70, 1.30),
        ("Churn", "monthly_churn_rate", 0.70, 1.30),
        ("CAC", "acquisition_cost_per_customer", 0.70, 1.30),
        ("Organic growth", "growth_rate_monthly", 0.50, 1.50),
        ("Marketing budget", "opex_marketing_monthly", 0.50, 1.50),
        ("Salaries", "opex_salaries_monthly", 0.70, 1.30),
        ("Variable cost / subscriber", "variable_cost_per_unit", 0.70, 1.30),
        ("Starting subscribers", "units_per_month_initial", 0.00, 2.00),
    ]

    rows = []
    for label, key, lo_m, hi_m in factors:
        base_val = float(base_params[key])
        be_low = break_even_month(run_with_override(base_params, key, base_val * lo_m, sens_months))
        be_high = break_even_month(
            run_with_override(base_params, key, base_val * hi_m, sens_months)
        )
        rows.append(
            {
                "factor": label,
                "base_month": base_be,
                "low_month": be_low,
                "high_month": be_high,
                "delta_low": be_low - base_be,
                "delta_high": be_high - base_be,
                "low_multiplier": lo_m,
                "high_multiplier": hi_m,
            }
        )

    result = pd.DataFrame(rows)
    result["swing"] = result[["delta_low", "delta_high"]].abs().max(axis=1)
    return result.sort_values("swing", ascending=True).drop(columns=["swing"])


def scenario_frames(params: dict[str, Any], months: int) -> dict[str, pd.DataFrame]:
    scenarios = {
        "Conservative": {
            "monthly_churn_rate": params["monthly_churn_rate"] * 1.50,
            "acquisition_cost_per_customer": params["acquisition_cost_per_customer"] * 1.40,
            "growth_rate_monthly": params["growth_rate_monthly"] * 0.50,
        },
        "Base": {},
        "Aggressive": {
            "monthly_churn_rate": params["monthly_churn_rate"] * 0.70,
            "acquisition_cost_per_customer": params["acquisition_cost_per_customer"] * 0.80,
            "growth_rate_monthly": params["growth_rate_monthly"] * 2.00,
        },
    }

    frames = {}
    for name, overrides in scenarios.items():
        scenario_params = copy.deepcopy(params)
        scenario_params.update(overrides)
        frames[name] = simulate(scenario_params, months=months).assign(scenario=name)
    return frames


def goal_seek(params: dict[str, Any], df: pd.DataFrame, months: int) -> pd.DataFrame:
    price = float(params["price_per_unit"])
    var_cost = float(params["variable_cost_per_unit"])
    churn = float(params["monthly_churn_rate"])
    cac = float(params["acquisition_cost_per_customer"])
    gross_margin = price - var_cost
    economics = unit_economics(params)

    rows: list[dict[str, str]] = []

    subscribers_needed = fixed_cost(params) / gross_margin if gross_margin > 0 else float("inf")
    current_subscribers = float(df["subscribers"].iloc[-1])
    rows.append(
        {
            "Question": "Subscribers for operating break-even",
            "Current": f"{number(current_subscribers)} at month {months}",
            "Target": number(subscribers_needed),
            "Status": "OK" if current_subscribers >= subscribers_needed else "Needs work",
        }
    )

    max_churn = gross_margin / (3 * cac) if cac > 0 else float("inf")
    rows.append(
        {
            "Question": "Max churn for LTV:CAC >= 3x",
            "Current": f"{pct(churn)} / month, LTV:CAC {economics['ltv_to_cac_ratio']:.1f}x",
            "Target": f"<= {pct(max_churn)} / month",
            "Status": "OK" if churn <= max_churn else "Needs work",
        }
    )

    min_price = 3 * churn * cac + var_cost if churn > 0 else var_cost
    rows.append(
        {
            "Question": "Minimum price for LTV:CAC >= 3x",
            "Current": eur(price, 2),
            "Target": f">= {eur(min_price, 2)}",
            "Status": "OK" if price >= min_price else "Needs work",
        }
    )

    max_cac = 12 * gross_margin
    rows.append(
        {
            "Question": "Max CAC for payback <= 12 months",
            "Current": f"{eur(cac, 2)}, payback {economics['cac_payback_months']:.1f} months",
            "Target": f"<= {eur(max_cac, 2)}",
            "Status": "OK" if cac <= max_cac else "Needs work",
        }
    )

    sens_months = months * 3
    target_be = float(months)

    def _be_for(key: str, value: float) -> float:
        scenario_df = run_with_override(params, key, value, sens_months)
        return break_even_month(scenario_df)

    current_be = _be_for("opex_marketing_monthly", float(params["opex_marketing_monthly"]))
    if current_be <= target_be:
        marketing_target = f"Already OK, break-even at month {int(current_be)}"
        marketing_status = "OK"
    else:
        try:
            budget_needed = brentq(
                lambda budget: _be_for("opex_marketing_monthly", budget) - target_be,
                float(params["opex_marketing_monthly"]),
                float(params["opex_marketing_monthly"]) * 30,
                xtol=5,
            )
            marketing_target = f"{eur(budget_needed)} / month"
            marketing_status = "Needs work"
        except ValueError:
            marketing_target = f"Not reachable with marketing alone by month {months}"
            marketing_status = "Blocked"

    rows.append(
        {
            "Question": f"Marketing budget for break-even by month {months}",
            "Current": (
                f"{eur(params['opex_marketing_monthly'])} / month, BE month {int(current_be)}"
            ),
            "Target": marketing_target,
            "Status": marketing_status,
        }
    )

    if current_be <= target_be:
        salary_target = "Already OK"
        salary_status = "OK"
    else:
        try:
            max_salaries = brentq(
                lambda salary: _be_for("opex_salaries_monthly", salary) - target_be,
                0,
                float(params["opex_salaries_monthly"]),
                xtol=10,
            )
            salary_target = f"<= {eur(max_salaries)} / month"
            salary_status = "Needs work"
        except ValueError:
            salary_target = f"Not reachable by month {months} through salaries alone"
            salary_status = "Blocked"

    rows.append(
        {
            "Question": f"Max salaries for break-even by month {months}",
            "Current": f"{eur(params['opex_salaries_monthly'])} / month",
            "Target": salary_target,
            "Status": salary_status,
        }
    )

    return pd.DataFrame(rows)


def line_chart(
    data: pd.DataFrame,
    y_fields: list[str],
    title: str,
    y_title: str,
    colors: list[str] | None = None,
) -> alt.Chart:
    chart_data = data[["month", *y_fields]].melt("month", var_name="metric", value_name="value")
    color_scale = alt.Scale(range=colors) if colors else alt.Undefined
    return (
        alt.Chart(chart_data)
        .mark_line(point=False, strokeWidth=3)
        .encode(
            x=alt.X("month:Q", title="Month", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("value:Q", title=y_title),
            color=alt.Color("metric:N", title=None, scale=color_scale),
            tooltip=[
                alt.Tooltip("month:Q", title="Month", format=".0f"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("value:Q", title=y_title, format=",.0f"),
            ],
        )
        .properties(title=title, height=320)
        .interactive()
    )


def cash_chart(df: pd.DataFrame, params: dict[str, Any]) -> alt.LayerChart:
    base = alt.Chart(df).encode(x=alt.X("month:Q", title="Month", axis=alt.Axis(tickMinStep=1)))
    cash = base.mark_area(
        line={"color": "#1f7a5b", "strokeWidth": 3},
        color=alt.Gradient(
            gradient="linear",
            stops=[
                alt.GradientStop(color="#d8efe4", offset=0),
                alt.GradientStop(color="#ffffff", offset=1),
            ],
            x1=1,
            x2=1,
            y1=1,
            y2=0,
        ),
    ).encode(
        y=alt.Y("cash_balance_eur:Q", title=f"Cash balance ({CURRENCY})"),
        tooltip=[
            alt.Tooltip("month:Q", title="Month", format=".0f"),
            alt.Tooltip("cash_balance_eur:Q", title="Cash", format=",.0f"),
            alt.Tooltip("net_profit_eur:Q", title="Net profit", format=",.0f"),
        ],
    )
    zero = (
        alt.Chart(pd.DataFrame({"y": [0.0]}))
        .mark_rule(color="#c64232", strokeDash=[6, 4])
        .encode(y="y:Q")
    )
    capital = (
        alt.Chart(pd.DataFrame({"y": [float(params["founding_capital"])]}))
        .mark_rule(color="#2e6f95", strokeDash=[6, 4])
        .encode(y="y:Q")
    )
    return (
        (cash + zero + capital)
        .properties(title="Cash balance and payback line", height=340)
        .interactive()
    )


def sanity_table(economics: dict[str, float]) -> pd.DataFrame:
    rows = []
    checks = {
        "Gross margin": ("gross_margin_implied", economics["gross_margin_pct"], "gross margin"),
        "Monthly churn": ("monthly_churn_rate", economics["monthly_churn_rate"], "churn"),
        "LTV:CAC": ("ltv_to_cac_ratio", economics["ltv_to_cac_ratio"], "ratio"),
    }
    for label, (key, value, units) in checks.items():
        lo, hi = SANITY[key]
        rows.append(
            {
                "Metric": label,
                "Value": pct(value) if units != "ratio" else f"{value:.1f}x",
                "Healthy range": f"{pct(lo)} - {pct(hi)}"
                if units != "ratio"
                else f"{lo:.1f}x - {hi:.1f}x",
                "Status": "OK" if lo <= value <= hi else "WARN",
            }
        )
    return pd.DataFrame(rows)


def render_sidebar() -> bool:
    st.sidebar.header("Display")
    show_tables = st.sidebar.toggle("Show detailed tables", value=False)
    if st.sidebar.button("Reset inputs", use_container_width=True):
        st.session_state["calculator_params"] = DEFAULT_PARAMS.copy()
        st.session_state["calculator_editor_version"] = (
            st.session_state.get("calculator_editor_version", 0) + 1
        )
        st.rerun()
    return show_tables


def _input_rows(params: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for spec in INPUT_SPECS:
        key = spec["key"]
        rows.append(
            {
                "Group": spec["group"],
                "Variable": spec["label"],
                "Value": float(params[key]) * float(spec["scale"]),
                "Unit": spec["unit"],
                "Description": spec["description"],
                "key": key,
            }
        )
    return rows


def _params_from_rows(rows: pd.DataFrame) -> dict[str, Any]:
    params = DEFAULT_PARAMS.copy()
    warnings = []

    for _, row in rows.iterrows():
        key = str(row["key"])
        spec = next(item for item in INPUT_SPECS if item["key"] == key)
        value = float(row["Value"])
        min_value = float(spec["min"])
        if value < min_value:
            warnings.append(f"{spec['label']} was raised to minimum {min_value:g}.")
            value = min_value
        params[key] = value / float(spec["scale"])

    params["target_runway_months"] = int(round(float(params["target_runway_months"])))
    if params["target_runway_months"] < 1:
        params["target_runway_months"] = 1

    for warning in warnings:
        st.warning(warning)
    return params


def render_input_editor() -> tuple[dict[str, Any], int]:
    if "calculator_params" not in st.session_state:
        st.session_state["calculator_params"] = DEFAULT_PARAMS.copy()
    if "calculator_editor_version" not in st.session_state:
        st.session_state["calculator_editor_version"] = 0

    st.subheader("Inputs")
    st.caption(
        "Edit the `Value` column. Percentage variables are entered as percent, "
        "not decimals."
    )
    edited_rows = st.data_editor(
        pd.DataFrame(_input_rows(st.session_state["calculator_params"])),
        key=f"calculator_input_editor_{st.session_state['calculator_editor_version']}",
        use_container_width=True,
        hide_index=True,
        disabled=["Group", "Variable", "Unit", "Description", "key"],
        column_order=["Group", "Variable", "Value", "Unit", "Description"],
        column_config={
            "Value": st.column_config.NumberColumn("Value", step=0.1, format="%.2f"),
            "Group": st.column_config.TextColumn("Group", width="small"),
            "Variable": st.column_config.TextColumn("Variable", width="medium"),
            "Unit": st.column_config.TextColumn("Unit", width="medium"),
            "Description": st.column_config.TextColumn("Description", width="large"),
            "key": None,
        },
    )

    params = _params_from_rows(edited_rows)
    st.session_state["calculator_params"] = params.copy()
    return params, int(params["target_runway_months"])


def render_overview(df: pd.DataFrame, params: dict[str, Any], metrics: dict[str, Any]) -> None:
    col_a, col_b = st.columns([1.05, 1], gap="large")
    with col_a:
        st.altair_chart(cash_chart(df, params), use_container_width=True)
    with col_b:
        st.altair_chart(
            line_chart(
                df,
                ["revenue_eur", "total_cost_eur"],
                "Revenue vs costs",
                CURRENCY,
                ["#1f7a5b", "#c05a3f"],
            ),
            use_container_width=True,
        )

    col_c, col_d = st.columns([1, 1], gap="large")
    with col_c:
        st.altair_chart(
            line_chart(df, ["subscribers"], "Subscriber growth", "Subscribers", ["#2364aa"]),
            use_container_width=True,
        )
    with col_d:
        scenario_data = pd.concat(scenario_frames(params, len(df)).values(), ignore_index=True)
        st.altair_chart(
            alt.Chart(scenario_data)
            .mark_line(strokeWidth=3)
            .encode(
                x=alt.X("month:Q", title="Month", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("mrr_eur:Q", title=f"MRR ({CURRENCY})"),
                color=alt.Color(
                    "scenario:N",
                    title=None,
                    scale=alt.Scale(range=["#a45215", "#1f7a5b", "#2364aa"]),
                ),
                tooltip=[
                    alt.Tooltip("scenario:N", title="Scenario"),
                    alt.Tooltip("month:Q", title="Month", format=".0f"),
                    alt.Tooltip("mrr_eur:Q", title="MRR", format=",.0f"),
                ],
            )
            .properties(title="Scenario MRR comparison", height=320)
            .interactive(),
            use_container_width=True,
        )

    if show_negative_cash := metrics["cash_end_eur"] < 0:
        st.warning(f"Cash is negative by month {len(df)}: {eur(metrics['cash_end_eur'])}.")
    if not show_negative_cash and metrics["break_even_month"] is None:
        st.info(
            "The company preserves cash in the projection but does not reach monthly "
            "profitability yet."
        )


def render_leaky_bucket(df: pd.DataFrame, params: dict[str, Any]) -> None:
    churn_rate = float(params["monthly_churn_rate"])
    price = float(params["price_per_unit"])
    cac = float(params["acquisition_cost_per_customer"])
    growth_rate = float(params["growth_rate_monthly"])
    marketing = float(params["opex_marketing_monthly"])

    leaky = pd.DataFrame(
        {
            "month": df["month"],
            "Gross adds": df["new_paid"] + df["new_organic"],
            "Churn loss": -df["churned"],
            "Net adds": df["net_adds"],
        }
    )
    bars = leaky.melt("month", ["Gross adds", "Churn loss"], "movement", "subscribers")

    bar_chart = (
        alt.Chart(bars)
        .mark_bar()
        .encode(
            x=alt.X("month:Q", title="Month", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("subscribers:Q", title="Subscribers"),
            color=alt.Color(
                "movement:N", title=None, scale=alt.Scale(range=["#1f9d6a", "#c64232"])
            ),
            tooltip=[
                alt.Tooltip("month:Q", title="Month", format=".0f"),
                alt.Tooltip("movement:N", title="Movement"),
                alt.Tooltip("subscribers:Q", title="Subscribers", format=",.1f"),
            ],
        )
    )
    net_line = (
        alt.Chart(leaky)
        .mark_line(color="#17202a", strokeWidth=3)
        .encode(x="month:Q", y="Net adds:Q", tooltip=[alt.Tooltip("Net adds:Q", format=",.1f")])
    )
    zero = (
        alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#17202a", opacity=0.45).encode(y="y:Q")
    )
    st.altair_chart(
        (bar_chart + net_line + zero)
        .properties(title="Leaky bucket: acquisition vs churn", height=360)
        .interactive(),
        use_container_width=True,
    )

    monthly_paid_adds = marketing / cac if cac > 0 else 0.0
    if churn_rate > growth_rate:
        ceiling = monthly_paid_adds / (churn_rate - growth_rate)
        ceiling_text = f"{number(ceiling)} subscribers"
    else:
        ceiling = None
        ceiling_text = "not capped while organic growth is above churn"

    lost_mrr = float((df["churned"] * price).sum())
    replacement_cac = float((df["churned"] * cac).sum())
    half_churn_df = run_with_override(params, "monthly_churn_rate", churn_rate * 0.5, len(df))
    mrr_delta = float(half_churn_df["mrr_eur"].iloc[-1] - df["mrr_eur"].iloc[-1])

    current = df[["month", "mrr_eur"]].assign(case=f"Current churn {pct(churn_rate, 0)}")
    improved = half_churn_df[["month", "mrr_eur"]].assign(
        case=f"Churn reduced to {pct(churn_rate * 0.5, 0)}"
    )
    st.altair_chart(
        alt.Chart(pd.concat([current, improved], ignore_index=True))
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("month:Q", title="Month", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("mrr_eur:Q", title=f"MRR ({CURRENCY})"),
            color=alt.Color("case:N", title=None, scale=alt.Scale(range=["#c64232", "#1f9d6a"])),
            tooltip=[
                alt.Tooltip("case:N", title="Case"),
                alt.Tooltip("month:Q", title="Month", format=".0f"),
                alt.Tooltip("mrr_eur:Q", title="MRR", format=",.0f"),
            ],
        )
        .properties(title="Impact of halving churn", height=320)
        .interactive(),
        use_container_width=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Growth ceiling", ceiling_text)
    col2.metric("MRR lost to churn", eur(lost_mrr))
    col3.metric("CAC to replace churn", eur(replacement_cac))
    col4.metric(f"MRR gain at month {len(df)}", eur(mrr_delta), delta=eur(mrr_delta))


def render_sensitivity(params: dict[str, Any], months: int) -> None:
    cash_sens = sensitivity_tornado(params, months)
    cash_long = cash_sens.melt(
        id_vars=["factor", "low_multiplier", "high_multiplier"],
        value_vars=["delta_low", "delta_high"],
        var_name="case",
        value_name="delta_cash",
    )
    cash_long["case_label"] = cash_long.apply(
        lambda row: f"x{row['low_multiplier']:.2f}"
        if row["case"] == "delta_low"
        else f"x{row['high_multiplier']:.2f}",
        axis=1,
    )

    st.altair_chart(
        alt.Chart(cash_long)
        .mark_bar()
        .encode(
            y=alt.Y("factor:N", title=None, sort=alt.SortField("delta_cash", order="ascending")),
            x=alt.X("delta_cash:Q", title=f"Delta cash at month {months} ({CURRENCY})"),
            color=alt.condition(
                alt.datum.delta_cash >= 0,
                alt.value("#1f9d6a"),
                alt.value("#c64232"),
            ),
            tooltip=[
                alt.Tooltip("factor:N", title="Factor"),
                alt.Tooltip("case_label:N", title="Multiplier"),
                alt.Tooltip("delta_cash:Q", title="Delta cash", format=",.0f"),
            ],
        )
        .properties(title="One-way sensitivity: ending cash", height=340)
        .interactive(),
        use_container_width=True,
    )

    be_sens = breakeven_sensitivity(params, months)
    be_long = be_sens.melt(
        id_vars=["factor", "base_month", "low_multiplier", "high_multiplier"],
        value_vars=["delta_low", "delta_high"],
        var_name="case",
        value_name="delta_months",
    )
    be_long["case_label"] = be_long.apply(
        lambda row: f"x{row['low_multiplier']:.2f}"
        if row["case"] == "delta_low"
        else f"x{row['high_multiplier']:.2f}",
        axis=1,
    )

    st.altair_chart(
        alt.Chart(be_long)
        .mark_bar()
        .encode(
            y=alt.Y("factor:N", title=None, sort=alt.SortField("delta_months", order="ascending")),
            x=alt.X("delta_months:Q", title="Delta months to break-even"),
            color=alt.condition(
                alt.datum.delta_months <= 0,
                alt.value("#1f9d6a"),
                alt.value("#c64232"),
            ),
            tooltip=[
                alt.Tooltip("factor:N", title="Factor"),
                alt.Tooltip("case_label:N", title="Multiplier"),
                alt.Tooltip("delta_months:Q", title="Delta months", format=",.1f"),
            ],
        )
        .properties(title="What moves break-even timing", height=380)
        .interactive(),
        use_container_width=True,
    )

    with st.expander("Sensitivity tables"):
        st.dataframe(cash_sens, use_container_width=True, hide_index=True)
        st.dataframe(be_sens, use_container_width=True, hide_index=True)


def render_goal_seek(params: dict[str, Any], df: pd.DataFrame, months: int) -> None:
    goals = goal_seek(params, df, months)
    st.dataframe(goals, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Subscription Recurring Calculator",
        page_icon=":chart_with_upwards_trend:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    show_tables = render_sidebar()

    st.title("Subscription / Recurring Calculator")
    st.caption(
        f"Interactive calculator from `{Path(__file__).name}`. All amounts are in {CURRENCY}."
    )

    params, months = render_input_editor()
    df = simulate(params, months)
    metrics = computed_metrics(df, params)
    economics = unit_economics(params)

    metric_cols = st.columns(6)
    metric_cols[0].metric("LTV", eur(metrics["ltv_eur"]))
    metric_cols[1].metric("LTV:CAC", f"{metrics['ltv_to_cac_ratio']:.1f}x")
    metric_cols[2].metric("CAC payback", f"{metrics['cac_payback_months']:.1f} mo")
    metric_cols[3].metric(
        "Break-even",
        f"Month {metrics['break_even_month']}" if metrics["break_even_month"] else "Not reached",
    )
    metric_cols[4].metric("End MRR", eur(metrics["mrr_end_eur"]))
    metric_cols[5].metric("End cash", eur(metrics["cash_end_eur"]))

    st.dataframe(
        sanity_table(economics).style.map(
            lambda value: "color: #136f47; font-weight: 700"
            if value == "OK"
            else "color: #a45215; font-weight: 700"
            if value == "WARN"
            else "",
            subset=["Status"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    overview_tab, bucket_tab, sensitivity_tab, goal_tab, data_tab = st.tabs(
        ["Overview", "Leaky bucket", "Sensitivity", "Goal seek", "Data"]
    )
    with overview_tab:
        render_overview(df, params, metrics)
    with bucket_tab:
        render_leaky_bucket(df, params)
    with sensitivity_tab:
        render_sensitivity(params, months)
    with goal_tab:
        render_goal_seek(params, df, months)
    with data_tab:
        st.dataframe(df.round(2), use_container_width=True, hide_index=True)
        if show_tables:
            st.json(metrics)


if __name__ == "__main__":
    main()
