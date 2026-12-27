"""Price scenario generators for a risky asset.

All simulators return paths of shape ``(n_paths, n_steps + 1)`` with the
starting price in column 0. These are SDEs used to generate scenarios
for portfolio experiments: GBM, Heston stochastic volatility, Merton
jump diffusion, and a block bootstrap over real SPY history. They
produce price paths, nothing more.
"""

from dhl.markets.gbm import simulate_gbm
from dhl.markets.heston import simulate_heston
from dhl.markets.jump import simulate_merton
from dhl.markets.real import (
    block_bootstrap_paths,
    fetch_spy_daily_yahoo,
    fetch_ticker_daily_yahoo,
    load_aligned_returns,
    load_spy_daily,
    load_ticker_daily,
    log_returns,
)
# The bring-your-own returns names load lazily so that running
# ``python -m dhl.markets.user_returns`` does not import the module
# twice through this package first.
_USER_RETURNS_NAMES = {
    "ReturnsCsvError",
    "UserReturns",
    "load_user_returns_csv",
    "user_bootstrap_paths",
}


def __getattr__(name):
    if name in _USER_RETURNS_NAMES:
        from dhl.markets import user_returns

        return getattr(user_returns, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "simulate_gbm",
    "simulate_heston",
    "simulate_merton",
    "block_bootstrap_paths",
    "fetch_spy_daily_yahoo",
    "fetch_ticker_daily_yahoo",
    "load_aligned_returns",
    "load_spy_daily",
    "load_ticker_daily",
    "log_returns",
    "ReturnsCsvError",
    "UserReturns",
    "load_user_returns_csv",
    "user_bootstrap_paths",
]
