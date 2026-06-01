"""Compose the calculator + charts into a single Streamlit panel.

Call ``render_calculator_panel()`` from anywhere in a Streamlit app to render
the full calculator UI (inputs, summary metrics, charts, data) seeded from the
latest dialog SchemaSnapshot when a conversation is active.
"""

from __future__ import annotations

from hashlib import blake2s
from typing import TYPE_CHECKING, Any
from uuid import UUID

import pandas as pd
import streamlit as st

from venturescope.config import get_settings
from venturescope.ui import calculator as calc
from venturescope.ui import charts
from venturescope.ui import paywall_ui

if TYPE_CHECKING:
    from venturescope.contracts import BusinessDocument
    from venturescope.conversation.manager import ConversationManager


def _runtime_controls() -> tuple[int, int, int]:
    cols = st.columns(3)
    with cols[0]:
        projection_months = st.number_input(
            "Projection horizon",
            min_value=1,
            max_value=60,
            value=24,
            step=1,
            help="Months to simulate (max 60).",
        )
    with cols[1]:
        monte_carlo_runs = st.number_input(
            "Monte Carlo runs",
            min_value=0,
            max_value=5_000,
            value=1500,
            step=50,
            help="Set to 0 to skip Monte Carlo for faster reruns.",
        )
    with cols[2]:
        random_seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=10_000_000,
            value=42,
            step=1,
        )
    return int(projection_months), int(monte_carlo_runs), int(random_seed)


def _render_monte_carlo(sr) -> None:
    mc = sr.monte_carlo
    if mc is None:
        st.info("Monte Carlo was not run (set runs > 0).")
        return

    cols = st.columns(3)
    cols[0].metric(
        "P(cash-out in horizon)",
        calc.fmt_pct(mc.probability_cashout_within_projection),
    )
    cols[1].metric(
        "P(cash-out before target runway)",
        calc.fmt_pct(mc.probability_cashout_before_target),
    )
    cols[2].metric(
        "P(break-even before cash-out)",
        calc.fmt_pct(mc.probability_break_even_before_cashout),
    )

    st.altair_chart(charts.monte_carlo_ranges_chart(mc), use_container_width=True)
    st.dataframe(charts.monte_carlo_metrics_table(mc), use_container_width=True, hide_index=True)
    if mc.parameters_varied:
        st.caption("Parameters varied: " + ", ".join(mc.parameters_varied))
    if mc.warnings:
        for warning in mc.warnings:
            st.warning(warning)


def _render_data(sr, monthly: pd.DataFrame) -> None:
    st.dataframe(charts.summary_table(sr.summary), use_container_width=True, hide_index=True)
    st.markdown("**Monthly rows**")
    if monthly.empty:
        st.info("No monthly rows available.")
    else:
        st.dataframe(monthly.round(2), use_container_width=True, hide_index=True)


def _document_fingerprint(doc: BusinessDocument | None) -> str | None:
    if doc is None:
        return None
    return blake2s(doc.model_dump_json().encode(), digest_size=12).hexdigest()


def _document_for(
    manager: ConversationManager | None,
    conversation_id: UUID | None,
) -> BusinessDocument | None:
    if manager is None or conversation_id is None:
        return None
    return manager.latest_business_document(conversation_id)


def render_data_panel(
    manager: ConversationManager | None = None,
    conversation_id: UUID | None = None,
) -> None:
    """Parameter editor - dedicated 'Data' tab.

    Edits are written to ``st.session_state`` (via ``calc.render_input_editor``),
    the Calculator tab picks them up via ``calc.current_params``.
    """
    document = _document_for(manager, conversation_id)
    initial_params = calc.params_from_document(document)
    provenance = calc.provenance_from_document(document)
    formulas = calc.formulas_from_document(document)
    active_currency = calc.active_currency_from_document(document)

    if document is not None:
        filled = sum(1 for value in initial_params.values() if value is not None)
        st.caption(
            f"Loaded {filled}/{len(initial_params)} inputs from the dialog. "
            "Edit any value to override; empty cells must be filled manually."
        )
    else:
        st.caption("No dialog data yet. Fill the inputs manually or continue the conversation.")

    calc.render_input_editor(
        initial_params,
        provenance=provenance,
        formulas=formulas,
        active_currency=active_currency,
        source_fingerprint=_document_fingerprint(document),
    )


def render_calculator_panel(
    manager: ConversationManager | None = None,
    conversation_id: UUID | None = None,
    paywall_service: Any | None = None,
) -> None:
    """Render the calculation results (settings, summary, charts) in the current
    Streamlit container.

    Parameters are taken from ``st.session_state`` (populated by the Data tab) or,
    if the user hasn't opened Data yet, from the latest SchemaSnapshot.
    """
    if (
        st.session_state.get("paywall_modal_open") 
        and paywall_service is not None 
        and conversation_id is not None
    ):
        paywall_ui.render_payment_modal(paywall_service, conversation_id, get_settings())

    document = _document_for(manager, conversation_id)
    params = calc.current_params(document)

    st.subheader("Run settings")
    projection_months, monte_carlo_runs, random_seed = _runtime_controls()

    missing = calc.missing_input_specs(params)
    if missing:
        st.info(
            "Waiting for these inputs before running the calculation:\n\n"
            + "\n".join(f"- **{spec.label}** ({spec.group})" for spec in missing)
        )
        return

    try:
        result = calc.run_calculation(
            params,
            projection_months=projection_months,
            monte_carlo_runs=monte_carlo_runs,
            random_seed=random_seed,
        )
    except Exception as exc:  # noqa: BLE001 — surface any contract / calc failure
        st.error(f"Calculation failed: {exc}")
        return

    sr = result.computed.subscription_recurring if result.computed is not None else None
    if sr is None or sr.status.value != "SUCCESS":
        st.error(
            "Calculator did not produce a result.\n\n"
            f"status: {sr.status.value if sr else 'no computed block'}\n"
            f"errors: {sr.errors if sr else 'n/a'}"
        )
        return

    if sr.warnings:
        with st.expander(f"Warnings ({len(sr.warnings)})"):
            for warning in sr.warnings:
                st.warning(warning)

    st.subheader("Summary")
    calc.render_summary_metrics(sr.summary)

    monthly = calc.monthly_dataframe(result)
    launch_horizon = charts.launch_horizon_from(result)
    be = sr.summary.break_even_month.value
    co = sr.summary.cash_out_month.value

    chart_height = 480

    (
        cash_tab,
        mrr_tab,
        subs_tab,
        flow_tab,
        tornado_capital_tab,
        tornado_cash_tab,
        monte_carlo_tab,
        data_tab,
    ) = st.tabs(
        [
            "Cash balance",
            "MRR",
            "Subscribers",
            "Net cash flow",
            "Tornado: min capital",
            "Tornado: ending cash",
            "Monte Carlo",
            "Data",
        ]
    )

    def _open_payment_modal() -> None:
        st.session_state["paywall_modal_open"] = True
        st.rerun()

    is_unlocked = False
    if paywall_service is not None and conversation_id is not None:
        is_unlocked = paywall_service.is_unlocked(conversation_id)

    with cash_tab:
        st.altair_chart(
            charts.cash_balance_chart(
                monthly,
                launch_horizon=launch_horizon,
                break_even_month=be,
                cash_out_month=co,
            ).properties(height=chart_height),
            use_container_width=True,
        )
    with mrr_tab:
        if is_unlocked:
            st.altair_chart(
                charts.mrr_chart(monthly, launch_horizon=launch_horizon).properties(
                    height=chart_height
                ),
                use_container_width=True,
            )
        else:
            paywall_ui.render_locked_panel("MRR", _open_payment_modal)
    with subs_tab:
        if is_unlocked:
            st.altair_chart(
                charts.subscribers_chart(monthly, launch_horizon=launch_horizon).properties(
                    height=chart_height
                ),
                use_container_width=True,
            )
        else:
            paywall_ui.render_locked_panel("Subscribers", _open_payment_modal)
    with flow_tab:
        if is_unlocked:
            st.altair_chart(
                charts.net_cash_flow_chart(monthly, launch_horizon=launch_horizon).properties(
                    height=chart_height
                ),
                use_container_width=True,
            )
        else:
            paywall_ui.render_locked_panel("Net cash flow", _open_payment_modal)
    with tornado_capital_tab:
        if is_unlocked:
            st.altair_chart(
                charts.tornado_chart(
                    sr,
                    "minimum_capital_required",
                    x_title="Absolute impact on min capital (USD)",
                ).properties(height=chart_height),
                use_container_width=True,
            )
        else:
            paywall_ui.render_locked_panel("Tornado: min capital", _open_payment_modal)
    with tornado_cash_tab:
        if is_unlocked:
            st.altair_chart(
                charts.tornado_chart(
                    sr, "ending_cash", x_title="Absolute impact on ending cash (USD)"
                ).properties(height=chart_height),
                use_container_width=True,
            )
        else:
            paywall_ui.render_locked_panel("Tornado: ending cash", _open_payment_modal)
    with monte_carlo_tab:
        if is_unlocked:
            _render_monte_carlo(sr)
        else:
            paywall_ui.render_locked_panel("Monte Carlo", _open_payment_modal)
    with data_tab:
        _render_data(sr, monthly)
