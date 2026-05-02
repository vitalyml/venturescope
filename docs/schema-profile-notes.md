# Schema Profile Notes

These notes document parameter intent in profile JSON files. They are not loaded by the application.

## marketplace_platform

- `revenue_streams[0].price_per_unit`: Take Rate (Highest Impact)
- `revenue_streams[0].units_per_month_initial`: Scalability
- `customer_dynamics.acquisition_cost_per_customer`: Liquidity cost
- `customer_dynamics.monthly_churn_rate`: Retention

## project_contract

- `core.cash_gap_days`: Survival Metric (Priority 1)
- `revenue_streams[0].price_per_unit`: ACV
- `revenue_streams[0].units_per_month_initial`: Pipeline
- `core.team_size`: Capacity

## subscription_recurring

- `customer_dynamics.monthly_churn_rate`: Retention (LTV Driver)
- `revenue_streams[0].price_per_unit`: MRR base
- `customer_dynamics.acquisition_cost_per_customer`: Efficiency
- `revenue_streams[0].units_per_month_initial`: Starting point

## transactional_retail

- `revenue_streams[0].gross_margin_target`: Profitability foundation
- `revenue_streams[0].price_per_unit`: AOV
- `core.opex_rent_utilities_monthly`: Location cost
- `core.capex_initial`: Launch investment
