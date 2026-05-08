"""Altair charts driven by ``SubscriptionRecurringComputed`` output.

Each function takes the computed result (or pieces of it) and returns an
``alt.Chart`` ready for ``st.altair_chart``.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

from venturescope.contracts import (
    BusinessDocument,
    SubscriptionRecurringComputed,
    SubscriptionRecurringMonteCarloSummary,
    SubscriptionRecurringSummary,
)

C_BLUE = "#2364aa"
C_GREEN = "#1f7a5b"
C_RED = "#c64232"
C_ORANGE = "#e8892a"


def _ref_lines(
    *,
    launch_horizon: int,
    break_even_month: int | float | None,
    cash_out_month: int | float | None,
) -> alt.LayerChart | None:
    rows: list[dict[str, float | str]] = []
    if launch_horizon > 0:
        rows.append({"month": float(launch_horizon) + 0.5, "label": "launch", "color": C_ORANGE})
    if break_even_month is not None:
        rows.append({"month": float(break_even_month), "label": "break-even", "color": C_GREEN})
    if cash_out_month is not None:
        rows.append({"month": float(cash_out_month), "label": "cash-out", "color": C_RED})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5)
        .encode(
            x="month:Q",
            color=alt.Color("label:N", scale=alt.Scale(range=[r["color"] for r in rows])),
            tooltip=[alt.Tooltip("label:N"), alt.Tooltip("month:Q", format=".0f")],
        )
    )


def cash_balance_chart(
    monthly: pd.DataFrame,
    *,
    launch_horizon: int,
    break_even_month: int | float | None,
    cash_out_month: int | float | None,
) -> alt.LayerChart | alt.Chart | alt.FacetChart:
    base = (
        alt.Chart(monthly)
        .mark_area(
            line={"color": C_GREEN, "strokeWidth": 3},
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
        )
        .encode(
            x=alt.X("month:Q", title="Month", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("cash_balance:Q", title="USD"),
            tooltip=[
                alt.Tooltip("month:Q", title="Month", format=".0f"),
                alt.Tooltip("cash_balance:Q", title="Cash", format=",.0f"),
                alt.Tooltip("net_cash_flow:Q", title="Net flow", format=",.0f"),
            ],
        )
    )
    zero = (
        alt.Chart(pd.DataFrame({"y": [0.0]}))
        .mark_rule(color=C_RED, strokeDash=[6, 4])
        .encode(y="y:Q")
    )
    layers: list[alt.Chart | alt.LayerChart] = [base, zero]
    refs = _ref_lines(
        launch_horizon=launch_horizon,
        break_even_month=break_even_month,
        cash_out_month=cash_out_month,
    )
    if refs is not None:
        layers.append(refs)
    return alt.layer(*layers).properties(title="Cash balance", height=320).interactive()


def mrr_chart(
    monthly: pd.DataFrame, *, launch_horizon: int
) -> alt.LayerChart | alt.Chart | alt.FacetChart:
    line = (
        alt.Chart(monthly)
        .mark_line(color=C_GREEN, strokeWidth=3, point=False)
        .encode(
            x=alt.X("month:Q", title="Month", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("mrr_end:Q", title="MRR (USD/month)"),
            tooltip=[
                alt.Tooltip("month:Q", title="Month", format=".0f"),
                alt.Tooltip("mrr_end:Q", title="MRR", format=",.0f"),
            ],
        )
    )
    refs = _ref_lines(launch_horizon=launch_horizon, break_even_month=None, cash_out_month=None)
    chart = alt.layer(line, refs) if refs is not None else line
    return chart.properties(title="MRR", height=320).interactive()


def subscribers_chart(
    monthly: pd.DataFrame, *, launch_horizon: int
) -> alt.LayerChart | alt.Chart | alt.FacetChart:
    line = (
        alt.Chart(monthly)
        .mark_line(color=C_BLUE, strokeWidth=3, point=False)
        .encode(
            x=alt.X("month:Q", title="Month", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("subscribers_end:Q", title="Subscribers"),
            tooltip=[
                alt.Tooltip("month:Q", title="Month", format=".0f"),
                alt.Tooltip("subscribers_end:Q", title="Subscribers", format=",.1f"),
            ],
        )
    )
    refs = _ref_lines(launch_horizon=launch_horizon, break_even_month=None, cash_out_month=None)
    chart = alt.layer(line, refs) if refs is not None else line
    return chart.properties(title="Subscribers", height=320).interactive()


def net_cash_flow_chart(
    monthly: pd.DataFrame, *, launch_horizon: int
) -> alt.LayerChart | alt.Chart | alt.FacetChart:
    bars = (
        alt.Chart(monthly)
        .mark_bar()
        .encode(
            x=alt.X("month:Q", title="Month", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("net_cash_flow:Q", title="USD"),
            color=alt.condition(
                alt.datum.net_cash_flow >= 0,
                alt.value(C_GREEN),
                alt.value(C_RED),
            ),
            tooltip=[
                alt.Tooltip("month:Q", title="Month", format=".0f"),
                alt.Tooltip("net_cash_flow:Q", title="Net flow", format=",.0f"),
            ],
        )
    )
    refs = _ref_lines(launch_horizon=launch_horizon, break_even_month=None, cash_out_month=None)
    chart = alt.layer(bars, refs) if refs is not None else bars
    return chart.properties(title="Net cash flow", height=320).interactive()


def _tornado_dataframe(sr: SubscriptionRecurringComputed, metric: str) -> pd.DataFrame:
    rows = []
    for row in sr.tornado:
        if row.metric_name != metric:
            continue
        label = (
            row.input_path.replace("revenue_streams[0].", "rs.")
            .replace("customer_dynamics.", "cd.")
            .replace("core.", "")
        )
        rows.append(
            {
                "input": label,
                "delta": row.delta_abs if row.delta_abs is not None else 0.0,
                "low": row.low_metric_value,
                "high": row.high_metric_value,
                "base": row.base_value,
                "range_source": row.range_source.value,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("delta", ascending=True).head(10)


def tornado_chart(sr: SubscriptionRecurringComputed, metric: str, *, x_title: str) -> alt.Chart:
    df = _tornado_dataframe(sr, metric)
    if df.empty:
        return (
            alt.Chart(pd.DataFrame({"msg": [f"No tornado rows for {metric}"]}))
            .mark_text()
            .encode(text="msg:N")
            .properties(height=120)
        )
    return (
        alt.Chart(df)
        .mark_bar(color=C_BLUE, opacity=0.85)
        .encode(
            y=alt.Y("input:N", title=None, sort=None),
            x=alt.X("delta:Q", title=x_title),
            tooltip=[
                alt.Tooltip("input:N", title="Input"),
                alt.Tooltip("base:Q", title="Base", format=",.2f"),
                alt.Tooltip("low:Q", title="Low metric", format=",.2f"),
                alt.Tooltip("high:Q", title="High metric", format=",.2f"),
                alt.Tooltip("delta:Q", title="Abs impact", format=",.2f"),
                alt.Tooltip("range_source:N", title="Range source"),
            ],
        )
        .properties(title=f"Tornado: {metric}", height=320)
        .interactive()
    )


_MC_METRIC_LABELS: dict[str, str] = {
    "ending_cash": "Ending cash",
    "minimum_capital_required": "Minimum capital required",
    "runway_months": "Runway (months)",
    "break_even_month": "Break-even month",
    "ltv_to_cac_ratio": "LTV / CAC",
}

_MC_METRIC_GROUPS: list[tuple[str, str, list[str]]] = [
    ("Cash ($)", "$,.0f", ["ending_cash", "minimum_capital_required"]),
    ("Months", ".1f", ["runway_months", "break_even_month"]),
    ("Ratio", ".2f", ["ltv_to_cac_ratio"]),
]


def monte_carlo_ranges_chart(
    mc: SubscriptionRecurringMonteCarloSummary,
) -> alt.Chart | alt.LayerChart | alt.FacetChart | alt.VConcatChart:
    rows_by_metric: dict[str, dict[str, float | str | None]] = {}
    for metric in mc.metrics:
        if metric.p05 is None or metric.p95 is None:
            continue
        rows_by_metric[metric.metric_name] = {
            "metric": _MC_METRIC_LABELS.get(metric.metric_name, metric.metric_name),
            "p05": metric.p05,
            "p50": metric.p50,
            "p95": metric.p95,
            "mean": metric.mean,
        }
    if not rows_by_metric:
        return (
            alt.Chart(pd.DataFrame({"msg": ["No Monte Carlo metrics"]}))
            .mark_text()
            .encode(text="msg:N")
            .properties(height=120)
        )

    sub_charts: list[alt.LayerChart | alt.FacetChart] = []
    for group_title, x_format, metric_names in _MC_METRIC_GROUPS:
        group_rows = [rows_by_metric[name] for name in metric_names if name in rows_by_metric]
        if not group_rows:
            continue
        sub_charts.append(_mc_range_subchart(pd.DataFrame(group_rows), group_title, x_format))

    title = f"Monte Carlo P05-P95 ranges ({mc.runs:,} runs, seed={mc.random_seed})"
    if len(sub_charts) == 1:
        return sub_charts[0].properties(title=title)
    return alt.vconcat(*sub_charts, spacing=12).properties(title=title)


def _mc_range_subchart(
    df: pd.DataFrame, x_title: str, x_format: str
) -> alt.LayerChart | alt.FacetChart:
    base = alt.Chart(df).encode(y=alt.Y("metric:N", title=None, sort=None))
    interval = base.mark_bar(opacity=0.45, color="#a8c5da", size=14).encode(
        x=alt.X("p05:Q", title=x_title, axis=alt.Axis(format=x_format)),
        x2="p95:Q",
        tooltip=[
            alt.Tooltip("metric:N", title="Metric"),
            alt.Tooltip("p05:Q", format=",.2f"),
            alt.Tooltip("p50:Q", format=",.2f"),
            alt.Tooltip("p95:Q", format=",.2f"),
            alt.Tooltip("mean:Q", format=",.2f"),
        ],
    )
    p50 = base.mark_circle(color="#1f4e79", size=120).encode(x="p50:Q")
    mean = base.mark_point(color=C_ORANGE, shape="diamond", size=110, filled=True).encode(
        x="mean:Q"
    )
    return alt.layer(interval, p50, mean).properties(height=max(80, 32 * len(df) + 40))


def monte_carlo_probabilities(mc: SubscriptionRecurringMonteCarloSummary) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Probability": "Cash-out within projection",
                "Value": mc.probability_cashout_within_projection,
            },
            {
                "Probability": "Cash-out before target runway",
                "Value": mc.probability_cashout_before_target,
            },
            {
                "Probability": "Break-even before cash-out",
                "Value": mc.probability_break_even_before_cashout,
            },
        ]
    )


def monte_carlo_metrics_table(mc: SubscriptionRecurringMonteCarloSummary) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "metric": m.metric_name,
                "p05": m.p05,
                "p50": m.p50,
                "p95": m.p95,
                "mean": m.mean,
            }
            for m in mc.metrics
        ]
    )


def summary_table(summary: SubscriptionRecurringSummary) -> pd.DataFrame:
    """Notebook-style flat metric table for the data tab."""

    def _row(label: str, param, fmt: str, suffix: str = "") -> dict[str, str]:
        if param.value is None:
            return {"metric": label, "value": param.status.value, "unit": suffix.strip()}
        return {"metric": label, "value": fmt.format(param.value), "unit": suffix.strip()}

    return pd.DataFrame(
        [
            _row("Gross margin %", summary.gross_margin_pct, "{:.1%}"),
            _row("LTV", summary.ltv, "${:,.0f}", "USD/subscriber"),
            _row("LTV:CAC", summary.ltv_to_cac_ratio, "{:.1f}x"),
            _row("CAC payback", summary.cac_payback_months, "{:.1f} mo"),
            _row("Ending subscribers", summary.ending_subscribers, "{:.0f}", "subscribers"),
            _row("Ending MRR", summary.ending_mrr, "${:,.0f}", "USD/month"),
            _row("Break-even month", summary.break_even_month, "{:.0f}", "month from today"),
            _row("Cash-out month", summary.cash_out_month, "{:.0f}", "month from today"),
            _row("Runway", summary.runway_months, "{:.1f}", "months"),
            _row("Ending cash", summary.ending_cash, "${:,.0f}", "USD"),
            _row("Min capital required", summary.minimum_capital_required, "${:,.0f}", "USD"),
            _row("Funding gap to break-even", summary.funding_gap_to_break_even, "${:,.0f}", "USD"),
            _row("Target buffer capital", summary.target_buffer_capital, "${:,.0f}", "USD"),
            _row("Median burn multiple", summary.median_burn_multiple, "{:.2f}", "ratio"),
        ]
    )


def launch_horizon_from(result: BusinessDocument) -> int:
    value = result.core.launch_horizon_months.value
    return int(value) if value is not None else 0
