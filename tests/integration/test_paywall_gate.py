from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from venturescope.ui import panel


@pytest.fixture
def mock_document() -> MagicMock:
    doc = MagicMock()
    # Mocking fields necessary for calc.current_params / run_calculation
    doc.subscription_recurring = MagicMock()
    return doc


@pytest.fixture
def mock_manager(mock_document: MagicMock) -> MagicMock:
    manager = MagicMock()
    manager.latest_business_document.return_value = mock_document
    return manager


@pytest.fixture
def mock_paywall_service() -> MagicMock:
    return MagicMock()


@pytest.fixture
def mock_calc_result() -> MagicMock:
    result = MagicMock()
    # computed.subscription_recurring.status.value = 'SUCCESS'
    sr = MagicMock()
    sr.status.value = "SUCCESS"
    sr.summary = MagicMock()
    sr.summary.break_even_month.value = 12
    sr.summary.cash_out_month.value = 24
    result.computed.subscription_recurring = sr
    return result


@patch("venturescope.ui.panel.st")
@patch("venturescope.ui.panel.calc")
@patch("venturescope.ui.panel.charts")
def test_locked_panel_short_circuits_chart_compute(
    mock_charts: MagicMock,
    mock_calc: MagicMock,
    mock_st: MagicMock,
    mock_manager: MagicMock,
    mock_paywall_service: MagicMock,
    mock_calc_result: MagicMock,
) -> None:
    # 1. Setup locked state
    mock_paywall_service.is_unlocked.return_value = False

    mock_calc.missing_input_specs.return_value = []
    mock_calc.run_calculation.return_value = mock_calc_result

    # Provide a mock context manager for tabs
    tab_mocks = [MagicMock() for _ in range(8)]
    mock_st.tabs.return_value = tab_mocks
    mock_st.session_state.get.return_value = False

    # 2. Call the panel rendering function
    panel.render_calculator_panel(
        manager=mock_manager,
        conversation_id=uuid4(),
        paywall_service=mock_paywall_service,
    )

    # 3. Verify
    # KPI metrics (summary) should always be rendered
    mock_calc.render_summary_metrics.assert_called_once()
    
    # Cash balance chart (free tab) should be rendered
    mock_charts.cash_balance_chart.assert_called_once()
    
    # Paid charts (e.g. MRR) should NOT be computed
    mock_charts.mrr_chart.assert_not_called()
    mock_charts.subscribers_chart.assert_not_called()
    mock_charts.net_cash_flow_chart.assert_not_called()


@patch("venturescope.ui.panel.st")
@patch("venturescope.ui.panel.calc")
@patch("venturescope.ui.panel.charts")
def test_unlocked_renders_all_charts(
    mock_charts: MagicMock,
    mock_calc: MagicMock,
    mock_st: MagicMock,
    mock_manager: MagicMock,
    mock_paywall_service: MagicMock,
    mock_calc_result: MagicMock,
) -> None:
    # 1. Setup unlocked state
    mock_paywall_service.is_unlocked.return_value = True

    mock_calc.missing_input_specs.return_value = []
    mock_calc.run_calculation.return_value = mock_calc_result

    # Provide a mock context manager for tabs
    tab_mocks = [MagicMock() for _ in range(8)]
    mock_st.tabs.return_value = tab_mocks
    mock_st.session_state.get.return_value = False

    # 2. Call the panel rendering function
    panel.render_calculator_panel(
        manager=mock_manager,
        conversation_id=uuid4(),
        paywall_service=mock_paywall_service,
    )

    # 3. Verify
    # KPI metrics (summary) should always be rendered
    mock_calc.render_summary_metrics.assert_called_once()
    
    # Free tab
    mock_charts.cash_balance_chart.assert_called_once()
    
    # Paid charts should also be computed now
    mock_charts.mrr_chart.assert_called_once()
    mock_charts.subscribers_chart.assert_called_once()
    mock_charts.net_cash_flow_chart.assert_called_once()
    # For tornado charts, it renders two
    assert mock_charts.tornado_chart.call_count == 2

@patch("venturescope.ui.panel.st")
@patch("venturescope.ui.panel.calc")
@patch("venturescope.ui.panel.charts")
def test_calculator_kpis_render_regardless_of_unlock(
    mock_charts: MagicMock,
    mock_calc: MagicMock,
    mock_st: MagicMock,
    mock_manager: MagicMock,
    mock_paywall_service: MagicMock,
    mock_calc_result: MagicMock,
) -> None:
    tab_mocks = [MagicMock() for _ in range(8)]
    mock_st.tabs.return_value = tab_mocks
    mock_st.session_state.get.return_value = False

    mock_calc.missing_input_specs.return_value = []
    mock_calc.run_calculation.return_value = mock_calc_result

    # Ensure it renders when locked
    mock_paywall_service.is_unlocked.return_value = False
    panel.render_calculator_panel(
        manager=mock_manager,
        conversation_id=uuid4(),
        paywall_service=mock_paywall_service,
    )
    assert mock_calc.render_summary_metrics.call_count == 1
    
    mock_calc.render_summary_metrics.reset_mock()

    # Ensure it renders when unlocked
    mock_paywall_service.is_unlocked.return_value = True
    panel.render_calculator_panel(
        manager=mock_manager,
        conversation_id=uuid4(),
        paywall_service=mock_paywall_service,
    )
    assert mock_calc.render_summary_metrics.call_count == 1

@patch("venturescope.ui.panel.paywall_ui.render_payment_modal")
@patch("venturescope.ui.panel.st")
@patch("venturescope.ui.panel.calc")
@patch("venturescope.ui.panel.charts")
def test_modal_trigger_opens_via_session_state(
    mock_charts: MagicMock,
    mock_calc: MagicMock,
    mock_st: MagicMock,
    mock_render_modal: MagicMock,
    mock_manager: MagicMock,
    mock_paywall_service: MagicMock,
    mock_calc_result: MagicMock,
) -> None:
    tab_mocks = [MagicMock() for _ in range(8)]
    mock_st.tabs.return_value = tab_mocks
    mock_st.session_state.get.side_effect = lambda k, d=None: True if k == "paywall_modal_open" else d

    mock_calc.missing_input_specs.return_value = []
    mock_calc.run_calculation.return_value = mock_calc_result

    panel.render_calculator_panel(
        manager=mock_manager,
        conversation_id=uuid4(),
        paywall_service=mock_paywall_service,
    )

    mock_render_modal.assert_called_once()


@patch("streamlit.dialog")
@patch("streamlit.fragment")
@patch("venturescope.ui.paywall_ui.st")
def test_polling_timeout(mock_st: MagicMock, mock_fragment: MagicMock, mock_dialog: MagicMock, mock_paywall_service: MagicMock) -> None:
    def dummy_decorator(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    mock_fragment.side_effect = dummy_decorator
    mock_dialog.side_effect = dummy_decorator

    # also make sure mock_st.fragment and mock_st.dialog are set in case it's accessed via st.
    mock_st.fragment = dummy_decorator
    mock_st.dialog = dummy_decorator

    from venturescope.ui import paywall_ui
    from venturescope.config import get_settings

    settings = get_settings()
    settings.paywall_price_usdc = 0.01
    settings.paywall_polling_seconds = 0.1
    settings.paywall_polling_timeout_seconds = 0.1

    intent = MagicMock()
    intent.reference_pubkey = "REF123"
    intent.amount_atomic = 10000
    mock_paywall_service.get_or_create_pending_intent.return_value = intent

    # Simulate timeout reached
    mock_st.session_state.get.return_value = 0.2

    # Call the unwrapped function to bypass st.dialog StreamlitAPIException
    unwrapped_modal = getattr(paywall_ui.render_payment_modal, "__wrapped__")
    unwrapped_modal(mock_paywall_service, uuid4(), settings)
    
    mock_st.error.assert_any_call("Payment not detected within timeout. If you've paid, refresh the page.")


@patch("streamlit.dialog")
@patch("streamlit.fragment")
@patch("venturescope.ui.paywall_ui.st")
def test_simulated_payment_unlocks_and_closes_modal(mock_st: MagicMock, mock_fragment: MagicMock, mock_dialog: MagicMock, mock_paywall_service: MagicMock) -> None:
    def dummy_decorator(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    mock_fragment.side_effect = dummy_decorator
    mock_dialog.side_effect = dummy_decorator

    mock_st.fragment = dummy_decorator
    mock_st.dialog = dummy_decorator

    from venturescope.ui import paywall_ui
    from venturescope.config import get_settings
    
    settings = get_settings()
    settings.paywall_price_usdc = 0.01
    settings.paywall_polling_seconds = 0.1
    settings.paywall_polling_timeout_seconds = 5.0
    
    intent = MagicMock()
    intent.reference_pubkey = "REF123"
    mock_paywall_service.get_or_create_pending_intent.return_value = intent
    
    result = MagicMock()
    result.ok = True
    result.signature = "SIG123456789"
    mock_paywall_service.verify_and_unlock.return_value = result

    mock_st.session_state.get.return_value = 0.0
    mock_st.session_state.__setitem__ = MagicMock()

    unwrapped_modal = getattr(paywall_ui.render_payment_modal, "__wrapped__")
    unwrapped_modal(mock_paywall_service, uuid4(), settings)

    mock_st.success.assert_called_once()
    assert mock_st.session_state.__setitem__.call_args[0][0] == "paywall_modal_open"
    assert mock_st.session_state.__setitem__.call_args[0][1] is False
    mock_st.rerun.assert_called_once()
