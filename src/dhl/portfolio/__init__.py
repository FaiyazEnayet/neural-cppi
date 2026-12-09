"""Portfolio-side execution contracts (Stage 3 R5).

The exact trade-accounting kernel lives in
``dhl.backtest.execution`` and is reused unchanged; the execution
layer in ``dhl.portfolio.execution`` adds the no-trade filter around
it, leverage-financing costs with a collateral convention, and the
fee/schedule sensitivity analysis. Band definitions live in
``dhl.policies.trade_filter``.
"""
