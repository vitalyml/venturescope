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
#     display_name: Python (venturescope)
#     language: python
#     name: venturescope
# ---

# %% [markdown]
# # Subscription / Recurring Model — Calculator
#
# Калькулятор для профиля `subscription_recurring`. Берёт входные параметры из `BusinessSchema` и вычисляет `ComputedMetrics`.
#
# **Входные параметры** (собирает планер):
# - `RevenueStream`: цена, объём, рост, переменные затраты
# - `CustomerDynamics`: churn, CAC
# - `CoreSchema`: opex, капитал, горизонт
#
# **Выходные параметры** (вычисляет этот ноутбук → `ComputedMetrics`):
# - LTV, LTV:CAC, payback, break-even, runway
# - Помесячные проекции выручки, затрат, cash
#
# > Единственная ячейка для редактирования — **Parameters**. Всё остальное пересчитывается автоматически.

# %%
import math
import copy
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==== Parameters (BusinessSchema fields) ====
params = {
    # RevenueStream
    "price_per_unit": 12.0,            # EUR/мес на подписчика — типичная B2C точка (аналог Spotify, базовый SaaS)
    "units_per_month_initial": 0.0,    # стартовых платных подписчиков — начинаем с нуля (pre-launch)
    "variable_cost_per_unit": 1.5,     # EUR/мес на подписчика — переменные затраты (API, платёжная комиссия); даёт gross margin 87.5%
    "growth_rate_monthly": 0.05,       # 5% органический прирост от текущей базы в месяц — сарафанное радио, SEO

    # CustomerDynamics
    "monthly_churn_rate": 0.04,        # 4% подписчиков уходят каждый месяц — середина sanity range профиля [1%–8%]
    "acquisition_cost_per_customer":   # EUR за нового платного подписчика — подобрано так, чтобы LTV:CAC = 7.5x (в норме [3–10])
        35.0,                          # LTV = (12 − 1.5) / 0.04 = 262.5 EUR; 262.5 / 35 = 7.5

    # CoreSchema — ежемесячные постоянные расходы
    "opex_salaries_monthly": 3000.0,   # EUR/мес — 1 фаундер или part-time сотрудник в стране с невысокими зарплатами
    "opex_rent_utilities_monthly": 300.0,   # EUR/мес — коворкинг или домашний офис
    "opex_software_tools_monthly": 150.0,   # EUR/мес — SaaS-инструменты: GitHub, Notion, мониторинг и т.д.
    "opex_marketing_monthly": 500.0,   # EUR/мес — бюджет на платную рекламу; даёт ≈14 новых подписчиков/мес (500 / 35 CAC)
    "opex_other_monthly": 100.0,       # EUR/мес — прочие мелкие расходы: юридические, бухгалтерия

    # CoreSchema — капитал и горизонт
    "founding_capital": 10000.0,       # EUR — стартовый кэш на счёте (bootstrap без инвесторов)
    "target_runway_months": 18,        # месяцев — стандартный горизонт планирования перед следующим раундом или безубыточностью
    "effective_tax_rate": 0.20,        # 20% — средняя эффективная ставка налога на прибыль (EU)
}

# %% [markdown]
# ## Юнит-экономика

# %%
# Sanity ranges from subscription_recurring.json profile
SANITY = {
    "gross_margin_implied": (0.65, 0.90),
    "monthly_churn_rate":   (0.01, 0.08),
    "ltv_to_cac_ratio":     (3.0, 10.0),
}

price       = params["price_per_unit"]
var_cost    = params["variable_cost_per_unit"]
churn       = params["monthly_churn_rate"]
cac         = params["acquisition_cost_per_customer"]

gross_margin_per_unit = price - var_cost
gross_margin_pct      = gross_margin_per_unit / price if price > 0 else 0.0
ltv                   = gross_margin_per_unit / churn if churn > 0 else float("inf")
ltv_to_cac            = ltv / cac if cac > 0 else float("inf")
cac_payback_months    = cac / gross_margin_per_unit if gross_margin_per_unit > 0 else float("inf")

unit_econ = pd.Series({
    "price_per_unit_eur":        price,
    "variable_cost_per_unit_eur": var_cost,
    "gross_margin_per_unit_eur": gross_margin_per_unit,
    "gross_margin_pct":          gross_margin_pct,
    "monthly_churn_rate":        churn,
    "avg_lifetime_months":       1 / churn if churn > 0 else float("inf"),
    "ltv_eur":                   ltv,
    "cac_eur":                   cac,
    "ltv_to_cac_ratio":          ltv_to_cac,
    "cac_payback_months":        cac_payback_months,
})

print("=== Unit Economics ===")
print(unit_econ.to_string())

print("\n=== Sanity Checks ===")
checks = {
    "gross_margin_implied": gross_margin_pct,
    "monthly_churn_rate":   churn,
    "ltv_to_cac_ratio":     ltv_to_cac,
}
for key, val in checks.items():
    lo, hi = SANITY[key]
    status = "OK" if lo <= val <= hi else "WARN"
    print(f"  {status}  {key}: {val:.3f}  (range {lo}–{hi})")


# %% [markdown]
# ## Симуляция по месяцам

# %%
def simulate(params: dict[str, Any], months: int = 24) -> pd.DataFrame:
    price       = params["price_per_unit"]
    var_cost    = params["variable_cost_per_unit"]
    churn       = params["monthly_churn_rate"]
    cac         = params["acquisition_cost_per_customer"]
    growth_rate = params["growth_rate_monthly"]

    fixed_cost = (
        params["opex_salaries_monthly"]
        + params["opex_rent_utilities_monthly"]
        + params["opex_software_tools_monthly"]
        + params["opex_marketing_monthly"]
        + params["opex_other_monthly"]
    )
    marketing_budget = params["opex_marketing_monthly"]
    tax_rate = params["effective_tax_rate"]

    subs = params["units_per_month_initial"]
    cash = params["founding_capital"]

    rows = []
    for t in range(1, months + 1):
        # New subscribers: paid acquisition + organic growth on existing base
        new_paid = marketing_budget / cac if cac > 0 else 0.0
        new_organic = subs * growth_rate
        new_subs = new_paid + new_organic

        subs_next = subs * (1 - churn) + new_subs
        subs_next = max(0.0, subs_next)

        avg_subs = 0.5 * (subs + subs_next)

        revenue      = avg_subs * price
        var_costs    = avg_subs * var_cost
        gross_profit = revenue - var_costs - fixed_cost
        tax          = max(0.0, gross_profit) * tax_rate
        net_profit   = gross_profit - tax
        cash        += net_profit

        rows.append({
            "month":             t,
            "subscribers":       subs_next,
            "new_paid":          new_paid,
            "new_organic":       new_organic,
            "mrr_eur":           subs_next * price,
            "revenue_eur":       revenue,
            "variable_cost_eur": var_costs,
            "fixed_cost_eur":    fixed_cost,
            "gross_profit_eur":  gross_profit,
            "tax_eur":           tax,
            "net_profit_eur":    net_profit,
            "cash_balance_eur":  cash,
        })

        subs = subs_next

    return pd.DataFrame(rows)


# %%
months = params["target_runway_months"]
df = simulate(params, months=months)
df.head(10)


# %% [markdown]
# ## ComputedMetrics

# %%
def computed_metrics(df: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
    price    = params["price_per_unit"]
    var_cost = params["variable_cost_per_unit"]
    churn    = params["monthly_churn_rate"]
    cac      = params["acquisition_cost_per_customer"]

    gross_margin_per_unit = price - var_cost
    ltv          = gross_margin_per_unit / churn if churn > 0 else float("inf")
    ltv_to_cac   = ltv / cac if cac > 0 else float("inf")
    cac_payback  = cac / gross_margin_per_unit if gross_margin_per_unit > 0 else float("inf")

    # break_even_month: first month net_profit > 0
    be = df.loc[df["net_profit_eur"] > 0, "month"]
    break_even_month = int(be.iloc[0]) if not be.empty else None

    # payback_month: first month cash_balance >= founding_capital (recovered investment)
    # simplified: first month cash >= starting capital
    fc = params["founding_capital"]
    pb = df.loc[df["cash_balance_eur"] >= fc, "month"]
    payback_period_months = int(pb.iloc[0]) if not pb.empty else None

    # runway: months before cash hits 0 (based on month-1 burn if never profitable)
    burn_m1 = -df["net_profit_eur"].iloc[0]
    runway_months = round(fc / burn_m1, 1) if burn_m1 > 0 else float("inf")

    return pd.Series({
        # ComputedMetrics fields
        "ltv_eur":                    round(ltv, 2),
        "ltv_to_cac_ratio":           round(ltv_to_cac, 2),
        "cac_payback_months":         round(cac_payback, 1),
        "break_even_month":           break_even_month,
        "payback_period_months":      payback_period_months,
        "runway_months":              runway_months,
        # Snapshot
        "subscribers_end":            round(df["subscribers"].iloc[-1], 1),
        "mrr_end_eur":                round(df["mrr_eur"].iloc[-1], 2),
        "cash_end_eur":               round(df["cash_balance_eur"].iloc[-1], 2),
        "monthly_revenue_projection": df["revenue_eur"].round(2).tolist(),
        "monthly_costs_projection":   (df["variable_cost_eur"] + df["fixed_cost_eur"]).round(2).tolist(),
        "monthly_net_cash_projection": df["cash_balance_eur"].round(2).tolist(),
    })

computed = computed_metrics(df, params)
# Print everything except the long projection lists
print(computed.drop(["monthly_revenue_projection", "monthly_costs_projection", "monthly_net_cash_projection"]).to_string())


# %% [markdown]
# ## Графики

# %%
def plot_subscribers(df: pd.DataFrame):
    plt.figure()
    plt.plot(df["month"], df["subscribers"], label="Paid subscribers")
    plt.xlabel("Month")
    plt.ylabel("Subscribers")
    plt.title("Subscriber growth")
    plt.legend()
    plt.show()

def plot_mrr_vs_costs(df: pd.DataFrame):
    total_costs = df["variable_cost_eur"] + df["fixed_cost_eur"]
    plt.figure()
    plt.plot(df["month"], df["revenue_eur"], label="Revenue")
    plt.plot(df["month"], total_costs, label="Total costs")
    plt.xlabel("Month")
    plt.ylabel("EUR")
    plt.title("Revenue vs Costs")
    plt.legend()
    plt.show()

def plot_cash(df: pd.DataFrame):
    plt.figure()
    plt.plot(df["month"], df["cash_balance_eur"], label="Cash balance")
    plt.axhline(0, color="red", linestyle="--", linewidth=0.8, label="Zero")
    plt.axhline(params["founding_capital"], color="green", linestyle="--", linewidth=0.8, label="Capital recovered")
    plt.xlabel("Month")
    plt.ylabel("EUR")
    plt.title("Cash balance (payback when crosses starting capital)")
    plt.legend()
    plt.show()

plot_subscribers(df)
plot_mrr_vs_costs(df)
plot_cash(df)


# %% [markdown]
# ## Leaky Bucket: декомпозиция роста

# %%
def plot_leaky_bucket(df: pd.DataFrame, params: dict) -> None:
    churn_rate = params["monthly_churn_rate"]
    price      = params["price_per_unit"]
    cac        = params["acquisition_cost_per_customer"]
    growth_rate = params["growth_rate_monthly"]
    marketing  = params["opex_marketing_monthly"]

    prev_subs  = df["subscribers"].shift(1).fillna(params["units_per_month_initial"])
    gross_adds = df["new_paid"] + df["new_organic"]
    churned    = prev_subs * churn_rate
    net_adds   = gross_adds - churned

    # Steady-state ceiling: gross_adds = subs * churn при subs = const
    # new_paid + subs*growth = subs*churn  →  subs = new_paid / (churn - growth)
    monthly_paid_adds = marketing / cac if cac > 0 else 0.0
    if churn_rate > growth_rate:
        ceiling = monthly_paid_adds / (churn_rate - growth_rate)
        ceiling_label = f"Потолок роста при текущих параметрах: {ceiling:,.0f} подписчиков"
    else:
        ceiling = None
        ceiling_label = "Потолок не ограничен (органический рост > churn)"

    # Dollar impact
    lost_mrr          = churned * price
    replacement_cac   = churned * cac

    # Counterfactual: churn вдвое меньше
    df_half = run_with_override(params, "monthly_churn_rate", churn_rate * 0.5, len(df))

    # ── График 1: gross adds vs churn ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(df["month"],  gross_adds, color="#6cb86c", label="Новые подписчики (gross adds)")
    ax.bar(df["month"], -churned,    color="#e06c6c", label="Ушедшие (churn loss)")
    ax.plot(df["month"], net_adds, color="black", linewidth=1.5, label="Чистый прирост (net adds)")
    if ceiling is not None:
        ax.axhline(ceiling * churn_rate, color="gray", linestyle="--", linewidth=1,
                   label=f"Gross adds = churn при потолке")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Месяц")
    ax.set_ylabel("Подписчики")
    ax.set_title("Leaky Bucket: приток vs отток")
    ax.legend()
    plt.tight_layout()
    plt.show()

    # ── График 2: MRR counterfactual ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["month"],      df["mrr_eur"],      color="#e06c6c",
            label=f"MRR при текущем churn {churn_rate:.0%}")
    ax.plot(df_half["month"], df_half["mrr_eur"], color="#6cb86c", linestyle="--",
            label=f"MRR если churn снизить до {churn_rate*0.5:.0%}")
    ax.set_xlabel("Месяц")
    ax.set_ylabel("EUR")
    ax.set_title("Что даёт снижение churn вдвое")
    ax.legend()
    plt.tight_layout()
    plt.show()

    # ── Summary ───────────────────────────────────────────────────────────
    mrr_delta = df_half["mrr_eur"].iloc[-1] - df["mrr_eur"].iloc[-1]
    print(f"Потолок роста:                     {ceiling_label}")
    print(f"Потери MRR от churn за {len(df)} мес.:    €{lost_mrr.sum():,.0f}")
    print(f"CAC на замену ушедших за {len(df)} мес.:  €{replacement_cac.sum():,.0f}  "
          f"(столько стоит просто держать базу на месте)")
    print(f"Прибавка MRR от churn÷2 к мес.{len(df)}:  +€{mrr_delta:,.0f}/мес")


plot_leaky_bucket(df, params)


# %% [markdown]
# ## Sensitivity (tornado)

# %%
def run_with_override(base: dict, key: str, val: float, months: int) -> pd.DataFrame:
    p = copy.deepcopy(base)
    p[key] = val
    return simulate(p, months=months)

def sensitivity_tornado(base_params: dict, months: int) -> pd.DataFrame:
    base_df  = simulate(base_params, months=months)
    base_end = float(base_df["cash_balance_eur"].iloc[-1])

    # critical_parameters from subscription_recurring.json
    factors = [
        ("monthly_churn_rate",              0.70, 1.30),
        ("price_per_unit",                  0.70, 1.30),
        ("acquisition_cost_per_customer",   0.70, 1.30),
        ("units_per_month_initial",         0.50, 1.50),
        ("opex_salaries_monthly",           0.70, 1.30),
        ("growth_rate_monthly",             0.50, 1.50),
    ]

    results = []
    for key, lo_m, hi_m in factors:
        base_val = float(base_params[key])
        df_lo = run_with_override(base_params, key, base_val * lo_m, months)
        df_hi = run_with_override(base_params, key, base_val * hi_m, months)
        end_lo = float(df_lo["cash_balance_eur"].iloc[-1])
        end_hi = float(df_hi["cash_balance_eur"].iloc[-1])
        results.append({"factor": key, "delta_low": end_lo - base_end, "delta_high": end_hi - base_end})

    res = pd.DataFrame(results)
    res["swing"] = res[["delta_low", "delta_high"]].abs().max(axis=1)
    res = res.sort_values("swing", ascending=True)

    plt.figure()
    y = np.arange(len(res))
    plt.barh(y, res["delta_low"],  label="Low (×lo)")
    plt.barh(y, res["delta_high"], label="High (×hi)")
    plt.yticks(y, res["factor"])
    plt.axvline(0)
    plt.xlabel(f"Δ cash at month {months} vs base (EUR)")
    plt.title("One-way sensitivity (tornado)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return res.drop(columns=["swing"])

sens = sensitivity_tornado(params, months=months)
sens


# %% [markdown]
# ## Что больше всего влияет на срок выхода в прибыль?

# %%
def break_even_month(df: pd.DataFrame) -> float:
    """Месяц первой операционной прибыли. Если не достигнута — возвращает len(df)+1 (за горизонтом)."""
    hit = df.loc[df["net_profit_eur"] > 0, "month"]
    return float(hit.iloc[0]) if not hit.empty else float(len(df) + 1)


def breakeven_sensitivity(base_params: dict, base_months: int) -> pd.DataFrame:
    # Горизонт для sensitivity — втрое длиннее, чтобы break-even мог сдвигаться в обе стороны
    sens_months = base_months * 3

    base_df  = simulate(base_params, months=sens_months)
    base_be  = break_even_month(base_df)

    factors = [
        # (название для графика, ключ в params, множитель_low, множитель_high)
        ("Цена подписки",           "price_per_unit",               0.70, 1.30),
        ("Отток (churn)",           "monthly_churn_rate",            0.70, 1.30),
        ("CAC",                     "acquisition_cost_per_customer", 0.70, 1.30),
        ("Органический рост",       "growth_rate_monthly",           0.50, 1.50),
        ("Бюджет на маркетинг",     "opex_marketing_monthly",        0.50, 1.50),
        ("Зарплаты (opex)",         "opex_salaries_monthly",         0.70, 1.30),
        ("Переменные затраты/юзер", "variable_cost_per_unit",        0.70, 1.30),
        ("Стартовых подписчиков",   "units_per_month_initial",       0.00, 2.00),
    ]

    results = []
    for label, key, lo_m, hi_m in factors:
        base_val = float(base_params[key])
        df_lo = run_with_override(base_params, key, base_val * lo_m, sens_months)
        df_hi = run_with_override(base_params, key, base_val * hi_m, sens_months)
        be_lo = break_even_month(df_lo)
        be_hi = break_even_month(df_hi)
        results.append({
            "factor":     label,
            "base":       base_be,
            "low (×lo)":  be_lo,
            "high (×hi)": be_hi,
            "delta_low":  be_lo - base_be,   # < 0 = выходим раньше (лучше)
            "delta_high": be_hi - base_be,
        })

    res = pd.DataFrame(results)
    res["swing"] = res[["delta_low", "delta_high"]].abs().max(axis=1)
    res = res.sort_values("swing", ascending=True)

    # График
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(res))
    colors_lo = ["#e06c6c" if v > 0 else "#6cb86c" for v in res["delta_low"]]
    colors_hi = ["#e06c6c" if v > 0 else "#6cb86c" for v in res["delta_high"]]
    ax.barh(y - 0.2, res["delta_low"],  height=0.35, color=colors_lo, label="Значение ×lo")
    ax.barh(y + 0.2, res["delta_high"], height=0.35, color=colors_hi, label="Значение ×hi")
    ax.set_yticks(y)
    ax.set_yticklabels(res["factor"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Δ месяцев до break-even относительно базы\n(красный = позже, зелёный = раньше)")
    ax.set_title(f"Что влияет на срок выхода в прибыль?\n(база: месяц {int(base_be)}, горизонт анализа: {sens_months} мес.)")
    ax.legend()
    plt.tight_layout()
    plt.show()

    display_cols = ["factor", "base", "low (×lo)", "high (×hi)", "delta_low", "delta_high"]
    print(f"\nБазовый break-even: месяц {int(base_be)}  (горизонт анализа: {sens_months} мес.)")
    print(res[display_cols].to_string(index=False))
    return res


be_sens = breakeven_sensitivity(params, months)


# %% [markdown]
# ## Сценарии

# %%
scenarios = {
    "conservative": {
        "monthly_churn_rate":            params["monthly_churn_rate"] * 1.50,
        "acquisition_cost_per_customer": params["acquisition_cost_per_customer"] * 1.40,
        "growth_rate_monthly":           params["growth_rate_monthly"] * 0.50,
    },
    "base": {},
    "aggressive": {
        "monthly_churn_rate":            params["monthly_churn_rate"] * 0.70,
        "acquisition_cost_per_customer": params["acquisition_cost_per_customer"] * 0.80,
        "growth_rate_monthly":           params["growth_rate_monthly"] * 2.00,
    },
}

dfs = {}
for name, overrides in scenarios.items():
    p = copy.deepcopy(params)
    p.update(overrides)
    dfs[name] = simulate(p, months=months)

plt.figure()
for name, d in dfs.items():
    plt.plot(d["month"], d["mrr_eur"], label=f"MRR — {name}")
plt.xlabel("Month")
plt.ylabel("EUR")
plt.title("Scenario MRR comparison")
plt.legend()
plt.show()

plt.figure()
for name, d in dfs.items():
    plt.plot(d["month"], d["cash_balance_eur"], label=f"Cash — {name}")
plt.axhline(0, color="red", linestyle="--", linewidth=0.8)
plt.xlabel("Month")
plt.ylabel("EUR")
plt.title("Scenario cash balance comparison")
plt.legend()
plt.show()

# %% [markdown]
# ## Goal-Seek: что нужно изменить и насколько

# %%
from scipy.optimize import brentq

def goal_seek(params: dict, months: int) -> None:
    price    = params["price_per_unit"]
    var_cost = params["variable_cost_per_unit"]
    churn    = params["monthly_churn_rate"]
    cac      = params["acquisition_cost_per_customer"]
    gm       = price - var_cost

    fixed_cost = (
        params["opex_salaries_monthly"]
        + params["opex_rent_utilities_monthly"]
        + params["opex_software_tools_monthly"]
        + params["opex_marketing_monthly"]
        + params["opex_other_monthly"]
    )
    ltv       = gm / churn if churn > 0 else float("inf")
    ltv_to_cac = ltv / cac if cac > 0 else float("inf")
    payback   = cac / gm if gm > 0 else float("inf")

    def _ok(cond):  return "✅" if cond else "❌"

    rows = []

    # 1. Подписчики для операционного ноля
    subs_needed = fixed_cost / gm if gm > 0 else float("inf")
    current_subs = df["subscribers"].iloc[-1]
    rows.append({
        "Вопрос": "Подписчиков для операционного ноля",
        "Сейчас": f"{current_subs:.0f} (мес. {months})",
        "Цель": f"{subs_needed:.0f}",
        "": _ok(current_subs >= subs_needed),
    })

    # 2. Максимальный churn для LTV:CAC ≥ 3×
    max_churn = gm / (3 * cac) if cac > 0 else float("inf")
    rows.append({
        "Вопрос": "Макс. churn для LTV:CAC ≥ 3×",
        "Сейчас": f"{churn:.1%}/мес  (LTV:CAC = {ltv_to_cac:.1f}×)",
        "Цель": f"≤ {max_churn:.1%}/мес",
        "": _ok(churn <= max_churn),
    })

    # 3. Минимальная цена для LTV:CAC ≥ 3×
    min_price = 3 * churn * cac + var_cost if churn > 0 else var_cost
    rows.append({
        "Вопрос": "Мин. цена для LTV:CAC ≥ 3×",
        "Сейчас": f"€{price:.2f}",
        "Цель": f"≥ €{min_price:.2f}",
        "": _ok(price >= min_price),
    })

    # 4. Максимальный CAC для payback ≤ 12 мес
    max_cac = 12 * gm
    rows.append({
        "Вопрос": "Макс. CAC для payback ≤ 12 мес",
        "Сейчас": f"€{cac:.2f}  (payback = {payback:.1f} мес)",
        "Цель": f"≤ €{max_cac:.2f}",
        "": _ok(cac <= max_cac),
    })

    # 5. Маркетинговый бюджет для break-even к концу горизонта (численно)
    sens_months = months * 3

    def _be(budget):
        d = run_with_override(params, "opex_marketing_monthly", budget, sens_months)
        hit = d.loc[d["net_profit_eur"] > 0, "month"]
        return float(hit.iloc[0]) if not hit.empty else float(sens_months + 1)

    current_be = _be(params["opex_marketing_monthly"])
    target_be  = float(months)

    if current_be <= target_be:
        budget_answer = f"✅ Уже OK (break-even мес. {int(current_be)})"
    else:
        try:
            budget_needed = brentq(
                lambda b: _be(b) - target_be,
                params["opex_marketing_monthly"],
                params["opex_marketing_monthly"] * 30,
                xtol=5,
            )
            budget_answer = f"❌  нужно €{budget_needed:,.0f}/мес  (сейчас €{params['opex_marketing_monthly']:,.0f})"
        except ValueError:
            budget_answer = f"❌  недостижимо только маркетингом в {months} мес."

    rows.append({
        "Вопрос": f"Маркетинг для break-even к мес. {months}",
        "Сейчас": f"€{params['opex_marketing_monthly']:,.0f}/мес  (break-even мес. {int(current_be)})",
        "Цель": budget_answer,
        "": "",
    })

    # 6. Максимальные зарплаты для break-even к концу горизонта (численно)
    def _be_salaries(sal):
        d = run_with_override(params, "opex_salaries_monthly", sal, sens_months)
        hit = d.loc[d["net_profit_eur"] > 0, "month"]
        return float(hit.iloc[0]) if not hit.empty else float(sens_months + 1)

    if current_be <= target_be:
        salary_answer = f"✅ Уже OK"
    else:
        try:
            max_salaries = brentq(
                lambda s: _be_salaries(s) - target_be,
                0,
                params["opex_salaries_monthly"],
                xtol=10,
            )
            salary_answer = f"❌  макс. €{max_salaries:,.0f}/мес  (сейчас €{params['opex_salaries_monthly']:,.0f})"
        except ValueError:
            salary_answer = f"❌  break-even в {months} мес. недостижимо при любых зарплатах"

    rows.append({
        "Вопрос": f"Макс. зарплаты для break-even к мес. {months}",
        "Сейчас": f"€{params['opex_salaries_monthly']:,.0f}/мес",
        "Цель": salary_answer,
        "": "",
    })

    result = pd.DataFrame(rows)
    print("=" * 72)
    print("  GOAL-SEEK: что нужно изменить и насколько")
    print("=" * 72)
    for _, row in result.iterrows():
        print(f"\n  {row['']:<3} {row['Вопрос']}")
        print(f"      Сейчас : {row['Сейчас']}")
        print(f"      Нужно  : {row['Цель']}")
    print()


goal_seek(params, months)


# %%
