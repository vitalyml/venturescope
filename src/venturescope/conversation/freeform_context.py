"""Сборщик «полного контекста» законченного анализа в один Markdown-блок.

Поднято из прототипа ``notebooks/conversation/freeform_context.py`` (ветка
``feat/new-dialog``). Чистые функции, без I/O: каждая рендерит одну секцию,
``build_freeform_context`` сшивает их. Источник данных (document, transcript,
idea, research-лог) собирает вызывающая сторона — здесь только рендеринг.

Используется как grounding и платным free-form Q&A, и советником по рычагам
(``lever_advisor``). Декомпозиция (Level-1 компоненты + Level-2 формула)
рендерится рекурсивно — это центр продукта, поэтому потребитель контекста должен
уметь объяснить, ИЗ ЧЕГО собрано каждое число.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping
from typing import Any

from venturescope.contracts import BusinessDocument
from venturescope.contracts.parameters import Formula  # тип-подсказка в рендере декомпозиции

# Reuse the SAME schema-path -> input-key projection the Calculator UI uses, so
# the context never drifts from what the app renders. These are pure (no Streamlit).
from venturescope.ui.calculator import (
    INPUT_SPECS,
    formulas_from_document,  # {key: Formula | None}  -> decomposition (centerpiece)
    params_from_document,  # {key: float | None}
    provenance_from_document,  # {key: ParamProvenance}
)

# Synthesis-плейсхолдеры ADK/Gemini — это НЕ источники (ADR-0005 §A), не показываем их
# как ссылку и явно помечаем "AI synthesis".
_SYNTHESIS_HOSTS = {"gemini.google.com", "vertexaisearch.cloud.google.com"}

# Человекочитаемая расшифровка происхождения значения (вместо сырых USER/WEB/…).
_SOURCE_PHRASE = {
    "USER": "stated by the founder",
    "WEB": "web research",
    "DOCUMENT": "from an uploaded document",
    "DEFAULT": "default assumption (not researched)",
    "CALCULATED": "built from the components below",
}


# ── Числа и единицы ──────────────────────────────────────────────────────────────


def _fmt_num(value: float | int | None, *, decimals: int | None = None) -> str:
    if value is None:
        return "—"
    if decimals is not None:
        return f"{value:,.{decimals}f}"
    if isinstance(value, float) and value.is_integer():
        return f"{int(value):,}"
    if isinstance(value, float):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return f"{value:,}"


def _fmt_value(value: float | int | None, unit: str | None) -> str:
    text = _fmt_num(value)
    return f"{text} {unit}".strip() if unit else text


def _localize_unit(unit: str, currency: str) -> str:
    """Подставить валюту диалога вместо USD-плейсхолдера из INPUT_SPECS."""
    return unit.replace("USD", currency) if (unit and currency) else unit


def _conf(confidence: Any) -> str:
    """`Confidence: medium` либо пусто."""
    c = getattr(confidence, "value", confidence)
    return f"Confidence: {c}" if c else ""


# ── Происхождение значения (источник) ────────────────────────────────────────────


def _real_url(url: Any) -> tuple[str, str] | None:
    """(host, url) для настоящего http(s)-источника; None для synthesis-плейсхолдера."""
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return None
    host = url.split("//", 1)[-1].split("/", 1)[0]
    if host in _SYNTHESIS_HOSTS:
        return None
    return host, url


def _first_real_url(*candidates: Any) -> tuple[str, str] | None:
    for cand in candidates:
        items = cand if isinstance(cand, list | tuple) else (cand,)
        for item in items:
            found = _real_url(item)
            if found:
                return found
    return None


def _origin_from_provenance(prov: Any, has_breakdown: bool) -> str:
    """Однозначная фраза «как получено это значение»."""
    if has_breakdown:
        return "built from the components below"
    source = getattr(prov, "source", None)
    source = source.upper() if isinstance(source, str) else ""
    found = _first_real_url(
        getattr(prov, "source_refs", ()) or (), getattr(prov, "source_ref", None)
    )
    if found:
        host, url = found
        return f"web research ([{host}]({url}))"
    if source == "WEB":
        return "web research (AI synthesis — no public source link)"
    return _SOURCE_PHRASE.get(source, "origin unknown")


def _origin_from_component(comp: Any) -> str:
    found = _first_real_url(
        getattr(comp, "source_refs", ()) or (), getattr(comp, "source_url", None)
    )
    if found:
        host, url = found
        return f"web research ([{host}]({url}))"
    if comp.sub_formula is not None:
        return "built from the sub-breakdown below"
    if comp.source_url:  # ссылка была, но это synthesis-плейсхолдер
        return "web research (AI synthesis — no public source link)"
    return ""


# ── Декомпозиция (центр продукта): Level-1 компоненты + вложенные Level-2 формулы ──


def _clip(text: str, limit: int = 360) -> str:
    """Схлопнуть пробелы и обрезать длинное обоснование до читаемой длины."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _render_breakdown(formula: Formula, indent: int, rationale: Mapping[str, str]) -> list[str]:
    pad = "    " * indent
    lines = [f"{pad}breakdown: `{formula.expression}`"]
    for comp in formula.components:
        origin = _origin_from_component(comp)
        tail = f" — {origin}" if origin else ""
        lines.append(f"{pad}- {comp.label} = {_fmt_value(comp.value, comp.unit)}{tail}")
        basis = rationale.get(comp.label)
        if basis:
            lines.append(f"{pad}  Why this figure: {_clip(basis)}")
        if comp.sub_formula is not None:
            lines.extend(_render_breakdown(comp.sub_formula, indent + 1, rationale))
    return lines


# ── Секции ──────────────────────────────────────────────────────────────────────


def render_idea(idea: Mapping[str, Any]) -> str:
    lines = ["## Business idea", "", idea.get("description", "—"), ""]
    lines.append(
        f"- **Business profile:** "
        f"{idea.get('profile_display_name') or idea.get('profile_name', '—')}"
    )
    conf = idea.get("profile_confidence")
    if isinstance(conf, int | float):
        lines.append(f"- **Profile classification confidence:** {conf:.0%}")
    lines.append(f"- **Market / region:** {idea.get('location', '—')}")
    lines.append(f"- **Reporting currency:** {idea.get('currency', '—')}")
    lines.append(f"- **Language:** {idea.get('language', '—')}")
    if idea.get("router_rationale"):
        lines.append(f"- **Why this profile:** {idea['router_rationale']}")
    return "\n".join(lines)


def render_parameters(
    document: BusinessDocument, currency: str, rationale: Mapping[str, str]
) -> str:
    """Собранные входные параметры — каждый со смыслом, источником, обоснованием и декомпозицией."""
    params = params_from_document(document)
    provs = provenance_from_document(document)
    formulas = formulas_from_document(document)

    groups: OrderedDict[str, list[str]] = OrderedDict()
    for spec in INPUT_SPECS:
        value = params.get(spec.key)
        if value is None:
            continue
        formula = formulas.get(spec.key)
        prov = provs.get(spec.key)
        unit = _localize_unit(spec.unit, currency)

        parts = [f"Source: {_origin_from_provenance(prov, formula is not None)}"]
        conf = _conf(getattr(prov, "confidence", None))
        if conf:
            parts.append(conf)
        desc = (spec.description or "").strip()
        meaning = f" _{desc}_" if desc else ""
        head = f"- **{spec.label}** = {_fmt_value(value, unit)}.{meaning} — {'; '.join(parts)}"

        block = [head]
        basis = rationale.get(spec.key)
        if basis:
            block.append(f"  Why this figure: {_clip(basis)}")
        if formula is not None:
            block.extend(_render_breakdown(formula, 1, rationale))
        groups.setdefault(spec.group, []).append("\n".join(block))

    out = [
        "## Inputs collected",
        "_Format — **name** = value. The italic note is the meaning; "
        '"Source" is how the value was obtained (stated by the founder, web research with a '
        'link, a default assumption, or built from the indented breakdown). "Why this figure" '
        "is the research agent's reasoning for how the number was reached — assumptions, scope, "
        "and what was included or excluded; rely on it when you explain or defend a number. "
        '"breakdown" lines show the sub-values a number was composed from, each with its own '
        "source and reasoning._",
    ]
    for group, items in groups.items():
        out.append(f"\n### {group}")
        out.extend(items)
    return "\n".join(out)


# Какие KPI показывать и как форматировать (curated — не весь summary).
_KPI_SPECS: list[tuple[str, str, str]] = [
    ("ending_mrr", "Ending MRR", "money"),
    ("ending_subscribers", "Ending subscribers", "int"),
    ("ending_cash", "Ending cash", "money"),
    ("gross_margin_pct", "Gross margin", "pct"),
    ("ltv", "Lifetime value (LTV)", "money"),
    ("ltv_to_cac_ratio", "LTV : CAC ratio", "ratio"),
    ("cac_payback_months", "CAC payback", "months"),
    ("break_even_month", "Break-even month", "int"),
    ("runway_months", "Runway", "months"),
    ("minimum_capital_required", "Minimum capital required", "money"),
    ("funding_gap_to_break_even", "Funding gap to break-even", "money"),
]


def _fmt_kpi(value: float | None, kind: str, currency: str) -> str:
    if value is None:
        return "—"
    if kind == "money":
        return f"{_fmt_num(value, decimals=0)} {currency}"
    if kind == "pct":
        return f"{value * 100:.1f}%"  # контракт хранит долю (unit="fraction")
    if kind == "ratio":
        return f"{value:.2f}×"
    if kind == "months":
        return f"{_fmt_num(value)} months"
    if kind == "int":
        return f"{round(value):,}"
    return _fmt_num(value)


def render_computed(document: BusinessDocument, currency: str) -> str:
    computed = document.computed.subscription_recurring if document.computed else None
    if computed is None or str(getattr(computed.status, "value", computed.status)) != "SUCCESS":
        return "## Financial results (deterministic model)\n\n_No completed calculation on record._"

    summary = computed.summary
    lines = [
        "## Financial results (deterministic model)",
        "_Outputs of the financial model run on the inputs above._",
        "",
        "### Key metrics",
    ]
    for attr, label, kind in _KPI_SPECS:
        param = getattr(summary, attr, None)
        value = getattr(param, "value", None)
        if value is None:
            continue
        conf = _conf(getattr(param, "confidence", None))
        suffix = f" — {conf}" if conf else ""
        lines.append(f"- **{label}:** {_fmt_kpi(float(value), kind, currency)}{suffix}")

    drivers = [r for r in computed.tornado if r.delta_abs is not None]
    drivers.sort(key=lambda r: abs(r.delta_abs or 0.0), reverse=True)
    if drivers:
        lines.append("\n### Inputs the result is most sensitive to")
        # Один вход может влиять на несколько метрик — берём по одному (самому большому) на вход.
        seen_inputs: set[str] = set()
        for row in drivers:
            short = row.input_path.split(".")[-1]
            if short in seen_inputs:
                continue
            seen_inputs.add(short)
            delta = abs(row.delta_abs) if row.delta_abs is not None else 0.0
            lines.append(
                f"- **{short}**: varying it {_fmt_num(row.low_input_value)} … "
                f"{_fmt_num(row.high_input_value)} moves {row.metric_name} by ≈ "
                f"{_fmt_num(delta)}"
            )
            if len(seen_inputs) >= 5:
                break

    mc = computed.monte_carlo
    if mc is not None:
        lines.append(f"\n### Monte Carlo ({mc.runs} simulations)")

        def _pct(p: Any) -> str:
            return f"{p:.0%}" if isinstance(p, int | float) else "—"

        if mc.probability_cashout_within_projection is not None:
            lines.append(
                f"- Probability of running out of cash within the projection: "
                f"{_pct(mc.probability_cashout_within_projection)}"
            )
        if mc.probability_break_even_before_cashout is not None:
            lines.append(
                f"- Probability of reaching break-even before cash-out: "
                f"{_pct(mc.probability_break_even_before_cashout)}"
            )
        for m in mc.metrics:
            if m.p50 is not None:
                lines.append(
                    f"- {m.metric_name} range: {_fmt_num(m.p05)} (p05) … "
                    f"{_fmt_num(m.p50)} (median) … {_fmt_num(m.p95)} (p95)"
                )

    warnings = list(computed.warnings or [])
    if warnings:
        lines.append("\n### Model caveats")
        lines.extend(f"- {w}" for w in warnings)
    return "\n".join(lines)


def render_transcript(transcript: Iterable[Mapping[str, Any]]) -> str:
    lines = ["## Conversation transcript", "_The guided dialog, in order._", ""]
    for msg in transcript:
        who = "Founder" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"- **{who}:** {content}")
    return "\n".join(lines)


def render_research_queries(queries: Iterable[str]) -> str:
    queries = list(queries)
    if not queries:
        return ""
    lines = [
        "## Research queries run",
        "_The web searches performed to fill the inputs above. Values and their sources "
        "are listed per input and are not repeated here — this is only the search trail._",
        "",
    ]
    lines.extend(f"- {q}" for q in queries)
    return "\n".join(lines)


# ── Извлечение idea из документа (standalone-кейс без разговора) ───────────────────


def _core_str(doc: BusinessDocument, name: str) -> str | None:
    """Значение строкового core-параметра (gating-ответы region/currency)."""
    param = getattr(doc.core, name, None)
    value = getattr(param, "value", None)
    return value if isinstance(value, str) and value.strip() else None


def _currency_from_document(doc: BusinessDocument) -> str | None:
    """Первая валюта, проставленная на любом денежном параметре документа."""
    try:
        rs = doc.revenue_streams[0] if doc.revenue_streams else None
        candidates = [
            getattr(rs, "price_per_unit", None),
            getattr(rs, "variable_cost_per_unit", None),
            doc.core.opex_salaries_monthly,
            doc.core.founding_capital,
            doc.core.capex_initial,
        ]
        for p in candidates:
            cur = getattr(p, "currency", None)
            if cur:
                return cur
    except Exception:  # noqa: BLE001
        pass
    return None


def idea_from_document(document: BusinessDocument) -> dict[str, Any]:
    """Минимальный idea-брифинг ТОЛЬКО из документа (когда разговора нет — например,
    standalone Calculator-таб). Полный idea (с transcript/router_rationale) собирает
    вызывающая сторона из SQL/чекпойнтера."""
    return {
        "description": "(standalone calculator inputs — no idea brief on record)",
        "location": _core_str(document, "region"),
        "currency": _core_str(document, "currency") or _currency_from_document(document) or "USD",
        "language": None,
        "profile_name": getattr(document, "active_profile_name", None),
        "profile_display_name": None,
        "profile_confidence": None,
        "router_rationale": None,
    }


# ── Сборка полного контекста ─────────────────────────────────────────────────────


def build_freeform_context(
    *,
    document: BusinessDocument,
    idea: Mapping[str, Any],
    transcript: Iterable[Mapping[str, Any]] = (),
    research_queries: Iterable[str] = (),
    value_rationale: Mapping[str, str] | None = None,
) -> str:
    """Единый, однозначно интерпретируемый Markdown-контекст законченного анализа."""
    currency = str(idea.get("currency") or "USD")
    sections = [
        "# Business analysis — context",
        "",
        "_This describes ONE business analysis completed through a guided dialog and a "
        "deterministic financial model. Use ONLY the facts below — do not invent figures or "
        f"run new research. All money is in {currency} unless a line says otherwise._",
        render_idea(idea),
        render_parameters(document, currency, value_rationale or {}),
        render_computed(document, currency),
        render_transcript(transcript) if transcript else "",
        render_research_queries(research_queries),
    ]
    return "\n\n".join(s for s in sections if s).strip() + "\n"


__all__ = [
    "build_freeform_context",
    "idea_from_document",
    "render_computed",
    "render_idea",
    "render_parameters",
    "render_research_queries",
    "render_transcript",
]
