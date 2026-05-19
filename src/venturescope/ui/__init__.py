"""Streamlit UI components for the subscription/recurring calculator.

Three modules:
- calculator.py — editable input specs, builds BusinessDocument, runs calculator.
- charts.py     — Altair charts driven by the calculator's result document.
- panel.py      — render_calculator_panel() composes inputs, metrics, charts.
"""

from venturescope.ui.panel import render_calculator_panel
from venturescope.ui.settings_panel import build_session_budget, render_settings_panel

__all__ = [
    "build_session_budget",
    "render_calculator_panel",
    "render_settings_panel",
]
