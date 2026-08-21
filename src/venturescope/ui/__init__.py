"""Streamlit UI components for the subscription/recurring calculator.

Three modules:
- calculator.py — editable input specs, builds BusinessDocument, runs calculator.
- charts.py     — Altair charts driven by the calculator's result document.
- panel.py      — render_data_panel() / render_calculator_panel() compose the
  Data and Calculator tabs respectively.
"""

from venturescope.ui.panel import render_calculator_panel, render_data_panel
from venturescope.ui.settings_panel import build_session_budget, render_settings_panel

# NB: render_lever_advisor_panel is intentionally NOT re-exported here. It lives in
# ui/lever_panel.py and is imported directly (app.py) to avoid a circular import:
# lever_panel -> conversation.freeform_context -> ui.calculator -> ui/__init__.

__all__ = [
    "build_session_budget",
    "render_calculator_panel",
    "render_data_panel",
    "render_settings_panel",
]
