"""Тесты раскладки формулы под параметром в UI-калькуляторе.

Покрывает построение ``Formula`` из ``Parameter.components`` для двух кейсов:
- SUM-агрегат с компонентами-слагаемыми (например, opex_marketing_monthly).
- AVERAGE с источниками-вкладчиками (например, acquisition_cost_per_customer).
"""

from __future__ import annotations

from venturescope.contracts import (
    AtomicParameter,
    Parameter,
    ParameterAggregation,
    ParameterComponent,
    ParameterStatus,
    SourceType,
)
from venturescope.ui.calculator import (
    FormulaComponent,
    _formula_from_parameter,
)


def _component(
    key: str,
    *,
    value: float,
    unit: str = "USD/month",
    url: str | None = None,
    label_value: str | None = None,
) -> ParameterComponent:
    return ParameterComponent(
        key=key,
        label=AtomicParameter[str](
            value=label_value,
            status=ParameterStatus.FOUND if label_value else ParameterStatus.MISSING,
        ),
        value=AtomicParameter[float](
            value=value,
            unit=unit,
            status=ParameterStatus.FOUND,
            source=SourceType.WEB,
            source_ref=url,
            source_refs=[url] if url else [],
        ),
    )


def test_formula_for_sum_aggregate_renders_plus_separated_expression() -> None:
    param = Parameter[float](
        value=4200.0,
        unit="USD/month",
        status=ParameterStatus.FOUND,
        source=SourceType.WEB,
        aggregation=ParameterAggregation.SUM,
        components=[
            _component("fb_ads", value=1500.0, url="https://fb.example.com"),
            _component("google_ads", value=1800.0, url="https://google.example.com"),
            _component("content_team", value=900.0, url="https://contently.example.com"),
        ],
    )

    formula = _formula_from_parameter("opex_marketing_monthly", param)

    assert formula is not None
    assert formula.expression == "opex_marketing_monthly = fb_ads + google_ads + content_team"
    assert formula.components == (
        FormulaComponent("fb_ads", 1500.0, "USD/month", "https://fb.example.com"),
        FormulaComponent("google_ads", 1800.0, "USD/month", "https://google.example.com"),
        FormulaComponent("content_team", 900.0, "USD/month", "https://contently.example.com"),
    )


def test_formula_for_average_renders_avg_wrapper() -> None:
    param = Parameter[float](
        value=180.0,
        unit="USD",
        status=ParameterStatus.FOUND,
        source=SourceType.WEB,
        aggregation=ParameterAggregation.AVERAGE,
        components=[
            _component("stripe.com", value=140.0, unit="USD", url="https://stripe.example.com"),
            _component("baremetrics.com", value=180.0, unit="USD", url="https://b.example.com"),
            _component("profitwell.com", value=220.0, unit="USD", url="https://p.example.com"),
        ],
    )

    formula = _formula_from_parameter("acquisition_cost_per_customer", param)

    assert formula is not None
    assert formula.expression == (
        "acquisition_cost_per_customer = avg(stripe.com, baremetrics.com, profitwell.com)"
    )
    assert [c.label for c in formula.components] == [
        "stripe.com",
        "baremetrics.com",
        "profitwell.com",
    ]
    assert [c.value for c in formula.components] == [140.0, 180.0, 220.0]


def test_formula_uses_component_key_even_when_label_is_set() -> None:
    """В формуле используется ``component.key`` (snake_case-идентификатор), а не
    ``label.value`` — иначе длинное человекочитаемое описание превращает формулу
    в нечитаемое полотно текста (ARG: видели на проде с variable_cost_per_unit)."""
    param = Parameter[float](
        value=4200.0,
        unit="USD/month",
        status=ParameterStatus.FOUND,
        source=SourceType.WEB,
        aggregation=ParameterAggregation.SUM,
        components=[
            _component(
                "fb_ads",
                value=1500.0,
                label_value="Facebook Ads monthly spend for paid acquisition",
            ),
            _component(
                "google_ads",
                value=1800.0,
                label_value="Google Ads monthly budget across all campaigns",
            ),
        ],
    )

    formula = _formula_from_parameter("opex_marketing_monthly", param)

    assert formula is not None
    assert formula.expression == "opex_marketing_monthly = fb_ads + google_ads"


def test_formula_none_for_parameter_without_aggregation() -> None:
    """Один компонент или отсутствие aggregation — раскладывать нечего."""
    param_no_aggregation = Parameter[float](
        value=100.0,
        status=ParameterStatus.FOUND,
        components=[_component("a", value=50.0), _component("b", value=50.0)],
        # aggregation не задан
    )
    assert _formula_from_parameter("x", param_no_aggregation) is None

    param_single_component = Parameter[float](
        value=100.0,
        status=ParameterStatus.FOUND,
        aggregation=ParameterAggregation.SUM,
        components=[_component("only_one", value=100.0)],
    )
    assert _formula_from_parameter("x", param_single_component) is None

    param_no_components = Parameter[float](
        value=100.0,
        status=ParameterStatus.FOUND,
        aggregation=ParameterAggregation.SUM,
    )
    assert _formula_from_parameter("x", param_no_components) is None


def test_formula_none_for_missing_parameter() -> None:
    assert _formula_from_parameter("x", None) is None
