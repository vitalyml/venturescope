# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
# ---

# %% [markdown]
# # Telegram Bot — Payback & Growth Model (with Telethon capacity + channel post-rate heterogeneity)
#
# You can tune parameters and re-run to see **MRR, ad spend, cash balance (payback), and capacity pressure** over time.
#
# Core modeling “best practices” baked in:
# - Subscription modeling via **retention/churn** (contractual settings).
# - Growth from **paid acquisition + viral loop**.
# - Unit economics via explicit **cashflow** and **required funding** (peak cash deficit).
# - **Sensitivity analysis** to find the *real levers* before you scale.
#
# > This is intentionally a *pragmatic* model: it’s a sandbox for decision-making, not a financial audit.
#

# %%
import math
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# %%
# ==== Editable parameters (baseline) ====
params = {
    "initial": {"free_actives": 0.0, "paid_subscribers": 0.0},

    # Pricing + paid mix (aggregate ARPPU = pro*(1-team_share) + team*team_share)
    "pricing": {"pro_price_eur": 12.0, "team_price_eur": 49.0, "team_share": 0.10},

    # Payment processing (rough approximation; adjust to your provider)
    "payments": {"fee_pct": 0.03, "fee_fixed_eur": 0.25},

    # Acquisition:
    # - cpc: cost per click
    # - click_to_active: click -> user becomes "active free" (starts + receives at least 1 digest)
    # - k_viral: new actives per (A+P) per month from sharing
    "acquisition": {
        "cpc_eur": 0.35,
        "click_to_active": 0.20,
        "k_viral": 0.12,
        "saturation_cap_actives": None,  # optional saturation cap for virality
    },

    # Behavior:
    # - free_to_paid_monthly: monthly conversion among actives (simplified)
    # - churn_free_monthly: free active churn
    # - churn_paid_monthly: paid churn
    "behavior": {
        "free_to_paid_monthly": 0.012,
        "churn_free_monthly": 0.55,
        "churn_paid_monthly": 0.12,
    },

    # AI cost model:
    # base cost is for ~base_posts_per_digest posts; alpha controls scaling with prompt size
    "usage": {
        "pooled_topics": 5,
        "pooled_digests_per_topic_per_day": 1,
        "paid_digests_per_user_month": 30,
        "days_per_month": 30,
        "ai_cost_base_per_digest_eur": 0.003,
        "ai_cost_base_posts_per_digest": 60,
        "ai_cost_alpha": 0.8,
    },

    # Channel post-rate heterogeneity (1 post/day vs 20 posts/day)
    "traffic": {
        # Pool
        "pool_heavy_share": 0.20,
        "pool_posts_low": 1.0,
        "pool_posts_high": 20.0,

        # Custom channels
        "custom_heavy_share": 0.35,
        "custom_posts_low": 1.0,
        "custom_posts_high": 20.0,

        # Fraction of scanned posts that actually reaches the digest prompt (after filters)
        "pool_posts_used_in_digest": 0.015,
        "paid_posts_used_in_digest": 0.05,
    },

    # Telethon / MTProto "physical user" cost model:
    "telethon": {
        "pool_channels": 1000,
        "active_custom_per_pro": 5,
        "active_custom_per_team": 25,

        # Capacity constraints (both can bind)
        "channels_capacity_per_account": 800,
        "posts_capacity_per_account_day": 8000,

        "tg_account_cost_eur": 5.0,
        "min_accounts": 2,
    },

    "infra": {"server_cost_eur": 20.0, "misc_fixed_eur": 0.0},

    # Finance:
    # initial_investment_eur is your *available* initial cash (modeled as cash deficit at t=0)
    "finance": {
        "initial_investment_eur": 250.0,
        "month1_ad_spend_eur": 250.0,
        "reinvest_share_of_op_profit": 1.0,
        "payback_first": False,
        "ad_spend_cap_eur": None,
    },
}


# %%
def simulate_bot_business(params: Dict[str, Any], months: int = 24) -> pd.DataFrame:
    p = params

    # Pricing/mix
    price_pro = p["pricing"]["pro_price_eur"]
    price_team = p["pricing"]["team_price_eur"]
    team_share = p["pricing"]["team_share"]
    arppu = (1 - team_share) * price_pro + team_share * price_team

    # Payment fees
    fee_pct = p["payments"]["fee_pct"]
    fee_fixed = p["payments"]["fee_fixed_eur"]
    fee_per_paid = arppu * fee_pct + fee_fixed

    # Acquisition
    cpc = p["acquisition"]["cpc_eur"]
    click_to_active = p["acquisition"]["click_to_active"]
    k_viral = p["acquisition"]["k_viral"]
    sat_cap = p["acquisition"].get("saturation_cap_actives", None)

    # Behavior
    u = p["behavior"]["free_to_paid_monthly"]
    churn_free = p["behavior"]["churn_free_monthly"]
    churn_paid = p["behavior"]["churn_paid_monthly"]

    # Usage / AI costs
    topics = p["usage"]["pooled_topics"]
    digests_per_topic_per_day = p["usage"]["pooled_digests_per_topic_per_day"]
    days_per_month = p["usage"]["days_per_month"]

    base_ai_cost = p["usage"]["ai_cost_base_per_digest_eur"]
    base_posts_per_digest = p["usage"]["ai_cost_base_posts_per_digest"]
    alpha = p["usage"]["ai_cost_alpha"]

    paid_digests_per_user_month = p["usage"]["paid_digests_per_user_month"]

    # Telethon capacity/cost
    pool_channels = p["telethon"]["pool_channels"]
    active_custom_per_pro = p["telethon"]["active_custom_per_pro"]
    active_custom_per_team = p["telethon"]["active_custom_per_team"]
    channels_capacity_per_account = p["telethon"]["channels_capacity_per_account"]
    posts_capacity_per_account_day = p["telethon"]["posts_capacity_per_account_day"]
    tg_account_cost = p["telethon"]["tg_account_cost_eur"]
    tg_account_min = p["telethon"]["min_accounts"]

    # Traffic model
    traffic = p["traffic"]
    pool_avg = (1 - traffic["pool_heavy_share"]) * traffic["pool_posts_low"] + traffic["pool_heavy_share"] * traffic["pool_posts_high"]
    custom_avg = (1 - traffic["custom_heavy_share"]) * traffic["custom_posts_low"] + traffic["custom_heavy_share"] * traffic["custom_posts_high"]

    # Fixed costs
    fixed_base = p["infra"]["server_cost_eur"] + p["infra"].get("misc_fixed_eur", 0.0)

    # Finance
    init_invest = p["finance"]["initial_investment_eur"]
    month1_spend = p["finance"]["month1_ad_spend_eur"]
    reinvest_share = p["finance"]["reinvest_share_of_op_profit"]
    payback_first = p["finance"]["payback_first"]
    ad_spend_cap = p["finance"].get("ad_spend_cap_eur", None)

    # Initial states
    A = p["initial"]["free_actives"]
    P = p["initial"]["paid_subscribers"]
    cash = -init_invest
    prev_op_profit = 0.0

    rows = []
    for t in range(1, months + 1):
        # Ad spend policy
        if t == 1:
            ad_spend = month1_spend
        else:
            base = max(0.0, prev_op_profit)
            if payback_first and cash < 0:
                base *= 0.5
            ad_spend = reinvest_share * base
        if ad_spend_cap is not None:
            ad_spend = min(ad_spend, ad_spend_cap)

        # Acquisition: ads
        clicks = ad_spend / cpc if cpc > 0 else 0.0
        newA_ads = clicks * click_to_active

        # Acquisition: viral
        newA_viral = k_viral * (A + P)
        if sat_cap is not None and sat_cap > 0:
            newA_viral *= max(0.0, 1.0 - (A / sat_cap))

        # Upgrades
        candidate_actives = A + newA_ads + newA_viral
        upgrades = u * candidate_actives

        # Churn & state update
        A_next = (1 - churn_free) * A + newA_ads + newA_viral - upgrades
        P_next = (1 - churn_paid) * P + upgrades
        A_next = max(0.0, A_next)
        P_next = max(0.0, P_next)

        # Channel counts
        pro_paid = (1 - team_share) * P_next
        team_paid = team_share * P_next
        custom_channels = active_custom_per_pro * pro_paid + active_custom_per_team * team_paid
        needed_channels = pool_channels + custom_channels

        # Traffic load proxy
        posts_per_day = pool_channels * pool_avg + custom_channels * custom_avg
        posts_per_month = posts_per_day * days_per_month

        # Accounts needed by BOTH constraints
        by_channels = math.ceil(needed_channels / channels_capacity_per_account)
        by_posts = math.ceil(posts_per_day / posts_capacity_per_account_day) if posts_capacity_per_account_day > 0 else 0
        accounts_needed = max(tg_account_min, by_channels, by_posts)
        tg_cost = accounts_needed * tg_account_cost

        # AI cost scaling by post volume in the prompt (approx)
        pool_posts_per_digest = traffic["pool_posts_used_in_digest"] * pool_channels * pool_avg
        pool_cost_mult = 1.0 + alpha * max(0.0, (pool_posts_per_digest / base_posts_per_digest) - 1.0)
        ai_cost_pooled = topics * digests_per_topic_per_day * days_per_month * base_ai_cost * pool_cost_mult

        paid_posts_per_digest = traffic["paid_posts_used_in_digest"] * (custom_channels * custom_avg + pool_channels * pool_avg)
        paid_cost_mult = 1.0 + alpha * max(0.0, (paid_posts_per_digest / base_posts_per_digest) - 1.0)
        ai_cost_paid_per_user = paid_digests_per_user_month * base_ai_cost * paid_cost_mult

        # Revenue/costs
        P_avg = 0.5 * (P + P_next)
        revenue = arppu * P_avg
        var_cost = (fee_per_paid + ai_cost_paid_per_user) * P_avg
        fixed_cost = fixed_base + tg_cost + ai_cost_pooled

        op_profit = revenue - var_cost - fixed_cost
        net_profit = op_profit - ad_spend
        cash += net_profit

        rows.append({
            "month": t,
            "free_actives": A_next,
            "paid_subscribers": P_next,
            "ad_spend_eur": ad_spend,
            "clicks": clicks,
            "new_free_ads": newA_ads,
            "new_free_viral": newA_viral,
            "upgrades_to_paid": upgrades,
            "revenue_eur": revenue,
            "fixed_cost_eur": fixed_cost,
            "variable_cost_eur": var_cost,
            "op_profit_before_ads_eur": op_profit,
            "net_profit_after_ads_eur": net_profit,
            "cash_balance_eur": cash,
            "tg_accounts_needed": accounts_needed,
            "tg_cost_eur": tg_cost,
            "arppu_eur": arppu,
            "needed_channels": needed_channels,
            "custom_channels": custom_channels,
            "posts_per_day": posts_per_day,
            "posts_per_month": posts_per_month,
            "ai_cost_pooled_eur": ai_cost_pooled,
            "ai_cost_paid_per_user_eur": ai_cost_paid_per_user,
        })

        A, P = A_next, P_next
        prev_op_profit = op_profit

    return pd.DataFrame(rows)



# %%
# ==== Run baseline ====
months = 24
df = simulate_bot_business(params, months=months)
df.head(10)


# %%
def required_funding(df: pd.DataFrame) -> float:
    return max(0.0, -float(df["cash_balance_eur"].min()))

def payback_month(df: pd.DataFrame) -> int | None:
    for m, c in zip(df["month"], df["cash_balance_eur"]):
        if c >= 0:
            return int(m)
    return None

def summary(df: pd.DataFrame, params: Dict[str, Any]) -> pd.Series:
    funding = required_funding(df)
    cash_end = float(df["cash_balance_eur"].iloc[-1])
    mrr_end = float(df["arppu_eur"].iloc[-1] * df["paid_subscribers"].iloc[-1])
    return pd.Series({
        "months": int(df["month"].iloc[-1]),
        "payback_month": payback_month(df),
        "required_funding_eur": funding,
        "cash_end_eur": cash_end,
        "return_multiple_on_required_funding_x": (funding + cash_end) / funding if funding > 0 else np.nan,
        "paid_end": float(df["paid_subscribers"].iloc[-1]),
        "free_end": float(df["free_actives"].iloc[-1]),
        "mrr_end_eur": mrr_end,
        "ad_spend_last_eur": float(df["ad_spend_eur"].iloc[-1]),
        "tg_accounts_last": int(df["tg_accounts_needed"].iloc[-1]),
        "posts_per_day_last": float(df["posts_per_day"].iloc[-1]),
        "ai_cost_pooled_last_eur": float(df["ai_cost_pooled_eur"].iloc[-1]),
        "ai_cost_paid_per_user_last_eur": float(df["ai_cost_paid_per_user_eur"].iloc[-1]),
    })

summary(df, params)


# %%
# ==== Key plots (NO subplots: 1 chart = 1 figure) ====
def plot_users(df: pd.DataFrame):
    plt.figure()
    plt.plot(df["month"], df["free_actives"], label="Free actives")
    plt.plot(df["month"], df["paid_subscribers"], label="Paid subscribers")
    plt.xlabel("Month")
    plt.ylabel("Users")
    plt.title("Users over time")
    plt.legend()
    plt.show()

def plot_mrr_vs_ads(df: pd.DataFrame):
    plt.figure()
    mrr = df["arppu_eur"] * df["paid_subscribers"]
    plt.plot(df["month"], mrr, label="MRR (approx)")
    plt.plot(df["month"], df["ad_spend_eur"], label="Ad spend")
    plt.xlabel("Month")
    plt.ylabel("EUR")
    plt.title("MRR vs Ad spend")
    plt.legend()
    plt.show()

def plot_cash(df: pd.DataFrame):
    plt.figure()
    plt.plot(df["month"], df["cash_balance_eur"], label="Cash balance")
    plt.axhline(0)
    plt.xlabel("Month")
    plt.ylabel("EUR")
    plt.title("Cash balance (breakeven when crosses 0)")
    plt.legend()
    plt.show()

def plot_capacity(df: pd.DataFrame):
    plt.figure()
    plt.plot(df["month"], df["tg_accounts_needed"], label="TG accounts needed")
    plt.xlabel("Month")
    plt.ylabel("Accounts")
    plt.title("Telethon capacity pressure (accounts needed)")
    plt.legend()
    plt.show()

def plot_posts(df: pd.DataFrame):
    plt.figure()
    plt.plot(df["month"], df["posts_per_day"], label="Posts scanned per day (proxy)")
    plt.xlabel("Month")
    plt.ylabel("Posts/day")
    plt.title("Telegram load proxy (posts/day)")
    plt.legend()
    plt.show()

plot_users(df)
plot_mrr_vs_ads(df)
plot_cash(df)
plot_posts(df)
plot_capacity(df)


# %%
# ==== Sensitivity (tornado) ====
def run_with_override(base_params: Dict[str, Any], overrides: List[Tuple[List[str], Any]], months: int = 24) -> pd.DataFrame:
    import copy
    p = copy.deepcopy(base_params)
    for path, val in overrides:
        cur = p
        for key in path[:-1]:
            cur = cur[key]
        cur[path[-1]] = val
    return simulate_bot_business(p, months=months)

def sensitivity_tornado(base_params: Dict[str, Any], months: int = 24) -> pd.DataFrame:
    base_df = simulate_bot_business(base_params, months=months)
    base_end = float(base_df["cash_balance_eur"].iloc[-1])

    factors = [
        ("CPC", ["acquisition", "cpc_eur"], 0.7, 1.3),
        ("u: free→paid", ["behavior", "free_to_paid_monthly"], 0.7, 1.3),
        ("cP: churn paid", ["behavior", "churn_paid_monthly"], 0.7, 1.3),
        ("k: viral", ["acquisition", "k_viral"], 0.7, 1.3),
        ("Team share (mix)", ["pricing", "team_share"], 0.5, 1.5),
        ("Pool heavy share", ["traffic", "pool_heavy_share"], 0.7, 1.3),
    ]

    results = []
    for name, path, lo_m, hi_m in factors:
        cur = base_params
        for k in path:
            cur = cur[k]
        base_val = float(cur)

        lo_val = base_val * lo_m
        hi_val = base_val * hi_m
        if path[-1] in {"team_share", "pool_heavy_share"}:
            lo_val = max(0.0, min(1.0, lo_val))
            hi_val = max(0.0, min(1.0, hi_val))

        df_lo = run_with_override(base_params, [(path, lo_val)], months=months)
        df_hi = run_with_override(base_params, [(path, hi_val)], months=months)
        end_lo = float(df_lo["cash_balance_eur"].iloc[-1])
        end_hi = float(df_hi["cash_balance_eur"].iloc[-1])

        results.append({"factor": name, "delta_low": end_lo - base_end, "delta_high": end_hi - base_end})

    res = pd.DataFrame(results)
    res["swing"] = res[["delta_low", "delta_high"]].abs().max(axis=1)
    res = res.sort_values("swing", ascending=True)

    plt.figure()
    y = np.arange(len(res))
    plt.barh(y, res["delta_low"], label="Low (×0.7)")
    plt.barh(y, res["delta_high"], label="High (×1.3)")
    plt.yticks(y, res["factor"])
    plt.axvline(0)
    plt.xlabel(f"Δ cash at month {months} vs base (EUR)")
    plt.title("One-way sensitivity (tornado)")
    plt.legend()
    plt.show()

    return res.drop(columns=["swing"])

sens = sensitivity_tornado(params, months=months)
sens


# %%
# ==== Scenario comparison ====
import copy

scenarios = {
    "conservative": [
        (["acquisition","k_viral"], 0.07),
        (["behavior","free_to_paid_monthly"], 0.008),
        (["behavior","churn_paid_monthly"], 0.16),
        (["acquisition","cpc_eur"], 0.40),
    ],
    "base": [],
    "aggressive": [
        (["acquisition","k_viral"], 0.20),
        (["behavior","free_to_paid_monthly"], 0.018),
        (["behavior","churn_paid_monthly"], 0.09),
        (["acquisition","cpc_eur"], 0.30),
    ],
}

dfs = {}
for name, overrides in scenarios.items():
    p = copy.deepcopy(params)
    for path, val in overrides:
        cur = p
        for k in path[:-1]:
            cur = cur[k]
        cur[path[-1]] = val
    dfs[name] = simulate_bot_business(p, months=months)

plt.figure()
for name, d in dfs.items():
    plt.plot(d["month"], d["arppu_eur"]*d["paid_subscribers"], label=f"MRR — {name}")
plt.xlabel("Month")
plt.ylabel("EUR")
plt.title("Scenario MRR comparison")
plt.legend()
plt.show()

plt.figure()
for name, d in dfs.items():
    plt.plot(d["month"], d["cash_balance_eur"], label=f"Cash — {name}")
plt.axhline(0)
plt.xlabel("Month")
plt.ylabel("EUR")
plt.title("Scenario cash balance comparison")
plt.legend()
plt.show()


# %%
# ==== Optional: interactive sliders (if ipywidgets installed) ====
try:
    import ipywidgets as widgets
    from IPython.display import display, clear_output

    def rerun(cpc, k_viral, u, churn_paid, pool_heavy_share):
        params["acquisition"]["cpc_eur"] = float(cpc)
        params["acquisition"]["k_viral"] = float(k_viral)
        params["behavior"]["free_to_paid_monthly"] = float(u)
        params["behavior"]["churn_paid_monthly"] = float(churn_paid)
        params["traffic"]["pool_heavy_share"] = float(pool_heavy_share)

        d = simulate_bot_business(params, months=months)
        clear_output(wait=True)
        display(summary(d, params))
        plot_cash(d)
        plot_mrr_vs_ads(d)
        plot_posts(d)

    ui = widgets.VBox([
        widgets.FloatSlider(value=params["acquisition"]["cpc_eur"], min=0.1, max=1.0, step=0.01, description="CPC"),
        widgets.FloatSlider(value=params["acquisition"]["k_viral"], min=0.0, max=0.5, step=0.01, description="k_viral"),
        widgets.FloatSlider(value=params["behavior"]["free_to_paid_monthly"], min=0.0, max=0.05, step=0.001, description="u"),
        widgets.FloatSlider(value=params["behavior"]["churn_paid_monthly"], min=0.01, max=0.3, step=0.01, description="cP"),
        widgets.FloatSlider(value=params["traffic"]["pool_heavy_share"], min=0.0, max=1.0, step=0.01, description="pool_heavy"),
    ])
    out = widgets.interactive_output(rerun, {
        "cpc": ui.children[0],
        "k_viral": ui.children[1],
        "u": ui.children[2],
        "churn_paid": ui.children[3],
        "pool_heavy_share": ui.children[4],
    })
    display(ui, out)
except Exception as e:
    print("ipywidgets not available:", repr(e))


# %% [markdown]
# ## What to calibrate with your real data first
#
# 1. **CPC + click→active** (your real funnel)  
# 2. **Free→Paid conversion u** and **paid churn cP** (subscription viability)  
# 3. **Posts/day reality** for your pool and custom channels (rate limits + prompt size)  
# 4. **AI cost per digest** from your exact prompt + model (token accounting)
#
