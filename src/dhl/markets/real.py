"""Real market data: SPY daily bars and block-bootstrap path generation.

The committed ``data/spy_daily_2015.csv`` and ``data/spy_daily_2021.csv``
hold Yahoo Finance daily SPY bars (adjusted closes, 2015-01-02 to
2026-10-09), split in two only to keep each file small.
``fetch_spy_daily_yahoo`` refreshes them; it needs no API key.

``block_bootstrap_paths`` turns the historical log-return series into
synthetic price paths by resampling blocks of consecutive returns
(Kunsch, 1989). Blocks preserve the short-horizon dependence real
returns have (volatility clustering, mild autocorrelation) that iid
resampling would destroy. Circular wrapping avoids edge effects.
"""

import csv
import glob
import json
import os
import urllib.request

import numpy as np

from dhl.markets._validate import (
    check_positive,
    validate_counts,
    validate_positive_int,
)

YAHOO_CHART_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/SPY"
    "?period1=1420070400&period2=9999999999&interval=1d"
)

# 2007-01-01 UTC: start of the extended history covering the 2008 crisis.
# Training on 2008 gives the policy a true crash regime without touching
# the post-2020 held-out test sets.
YAHOO_PERIOD1_2007 = 1167609600

VIX_TICKER = "^VIX"

DATA_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "data"
)


def _write_parts(rows, data_dir=DATA_DIR):
    """Write rows to the two ``spy_daily_*.csv`` part files, split in half."""
    mid = len(rows) // 2
    paths = []
    for name, rs in (("spy_daily_2015.csv", rows[:mid]),
                     ("spy_daily_2021.csv", rows[mid:])):
        path = os.path.join(data_dir, name)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Date", "Open", "High", "Low", "Close", "AdjClose", "Volume"]
            )
            writer.writerows(rs)
        paths.append(path)
    return paths


def fetch_spy_daily_yahoo(data_dir=DATA_DIR):
    """Download SPY daily bars from Yahoo Finance and save as CSV parts.

    Returns the paths written. No API key needed. Raises on HTTP errors.
    """
    return fetch_ticker_daily_yahoo("SPY", data_dir=data_dir)


def fetch_ticker_daily_yahoo(ticker, data_dir=DATA_DIR, period1=None):
    """Download daily bars for any Yahoo ticker, saved as CSV parts.

    Writes ``{ticker}_daily_2015.csv`` and ``{ticker}_daily_2021.csv``
    (lowercase ticker), split in half like the SPY parts. No API key.

    Pass ``period1`` (unix timestamp) to override the default 2015+
    start date, e.g. ``YAHOO_PERIOD1_2007`` for full crisis history.
    """
    t = ticker.upper()
    url = YAHOO_CHART_URL.replace("/SPY?", f"/{t}?")
    if period1 is not None:
        url = url.replace("period1=1420070400", f"period1={int(period1)}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; neural-cppi)"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    result = payload["chart"]["result"][0]
    stamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    adj = result["indicators"]["adjclose"][0]["adjclose"]

    import datetime

    rows = []
    for i, ts in enumerate(stamps):
        if quote["close"][i] is None or adj[i] is None:
            continue
        day = datetime.datetime.fromtimestamp(
            ts, datetime.timezone.utc
        ).date().isoformat()
        rows.append(
            [
                day,
                f"{quote['open'][i]:.2f}",
                f"{quote['high'][i]:.2f}",
                f"{quote['low'][i]:.2f}",
                f"{quote['close'][i]:.2f}",
                f"{adj[i]:.2f}",
                quote["volume"][i],
            ]
        )
    mid = len(rows) // 2
    paths = []
    for name, rs in (
        (f"{t.lower()}_daily_2015.csv", rows[:mid]),
        (f"{t.lower()}_daily_2021.csv", rows[mid:]),
    ):
        path = os.path.join(data_dir, name)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Date", "Open", "High", "Low", "Close", "AdjClose", "Volume"]
            )
            writer.writerows(rs)
        paths.append(path)
    return paths


def committed_ticker_files(ticker, data_dir=DATA_DIR):
    """Sorted committed CSV part files backing one ticker.

    The returned paths are the files a genuine series is traceable
    to. Raises FileNotFoundError when a ticker has no committed
    file: a missing genuine series is never silently replaced by a
    simulated one.
    """
    files = sorted(
        glob.glob(os.path.join(data_dir, f"{ticker.lower()}_daily_*.csv"))
    )
    if not files:
        raise FileNotFoundError(f"no {ticker.lower()}_daily_*.csv "
                                f"parts in {data_dir}")
    return files


def load_ticker_daily(ticker, data_dir=DATA_DIR):
    """Load the committed daily CSV parts for one ticker.

    Same return format as :func:`load_spy_daily`.
    """
    t = ticker.lower()
    files = sorted(
        glob.glob(os.path.join(data_dir, f"{t}_daily_*.csv"))
    )
    if not files:
        raise FileNotFoundError(f"no {t}_daily_*.csv parts in {data_dir}")
    return _load_parts(files)


def _load_parts(files):
    dates = []
    cols = {k: [] for k in ("open", "high", "low", "close", "adjclose", "volume")}
    for fp in files:
        with open(fp, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dates.append(row["Date"])
                cols["open"].append(float(row["Open"]))
                cols["high"].append(float(row["High"]))
                cols["low"].append(float(row["Low"]))
                cols["close"].append(float(row["Close"]))
                cols["adjclose"].append(float(row["AdjClose"]))
                cols["volume"].append(float(row["Volume"]))
    if not dates:
        raise ValueError("committed daily parts hold no rows")
    if dates != sorted(dates) or len(set(dates)) != len(dates):
        raise ValueError(
            "committed daily parts must hold strictly increasing, "
            "unique dates; overlapping or shuffled parts would "
            "silently duplicate or reorder history")
    out = {"dates": dates}
    for k, v in cols.items():
        arr = np.asarray(v, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"committed daily column {k} is not finite")
        out[k] = arr
    if not np.all(out["adjclose"] > 0):
        raise ValueError("committed AdjClose values must be positive")
    return out


def _validate_tickers(tickers):
    tickers = list(tickers)
    if not tickers:
        raise ValueError("at least one ticker is required")
    if len(set(tickers)) != len(tickers):
        raise ValueError(f"tickers must be unique, got {tickers}")
    return tickers


def load_async_ticker_returns(tickers, data_dir=DATA_DIR):
    """Per-ticker log returns on each ticker's own committed history.

    Unlike :func:`load_aligned_returns` there is no inner join: each
    ticker keeps every date its committed files hold, so tickers with
    longer histories (SPY back to 2007, including the 2008 crisis)
    keep their early regimes while tickers that start in 2015 keep
    only theirs. No pre-inception price is ever invented: a ticker
    contributes exactly the dates its files hold.

    Returns a dict ``ticker -> {"dates": [...], "returns": np.array}``
    where ``dates[i]`` is the end date of ``returns[i]`` (the same
    convention as :func:`load_aligned_returns`).
    """
    out = {}
    for t in _validate_tickers(tickers):
        d = load_ticker_daily(t, data_dir=data_dir)
        dates = d["dates"]
        out[t] = {
            "dates": dates[1:],
            "returns": log_returns(d["adjclose"]),
        }
    return out


def load_aligned_returns(tickers, data_dir=DATA_DIR):
    """Load daily log returns for several tickers on their common dates.

    Returns ``(dates, rets)`` where ``dates`` is the sorted list of common
    trading dates and ``rets`` maps each ticker to its log-return array
    (length ``len(dates) - 1``). Inner join: a date must exist for every
    ticker. US-listed ETFs share a calendar, so almost nothing is lost.
    """
    tickers = _validate_tickers(tickers)
    series = {}
    for t in tickers:
        d = load_ticker_daily(t, data_dir=data_dir)
        series[t] = dict(zip(d["dates"], d["adjclose"]))
    common = sorted(set.intersection(*(set(s) for s in series.values())))
    rets = {}
    for t in tickers:
        prices = np.array([series[t][d] for d in common])
        rets[t] = log_returns(prices)
    return common, rets


def _part_files(data_dir=DATA_DIR):
    parts = sorted(glob.glob(os.path.join(data_dir, "spy_daily_*.csv")))
    if not parts:
        raise FileNotFoundError(f"no spy_daily_*.csv parts in {data_dir}")
    return parts


def load_spy_daily(path=None, data_dir=DATA_DIR):
    """Load the committed SPY daily CSV parts.

    Returns a dict with ``dates`` (list of str) and float arrays
    ``open``, ``high``, ``low``, ``close``, ``adjclose``, ``volume``.
    Pass ``path`` to load a single CSV file instead of the parts.
    Dates must be strictly increasing and unique and AdjClose must
    be finite and positive, so overlapping parts fail loudly instead
    of duplicating history.
    """
    files = [path] if path is not None else _part_files(data_dir)
    return _load_parts(files)


def log_returns(prices):
    """Log returns of a price series (length n - 1).

    Prices must be a one-dimensional series of at least two finite,
    positive values. A zero or negative price has no log return, so
    it raises instead of returning infinities or NaNs that would
    flow silently into bootstrap paths.
    """
    p = np.asarray(prices, dtype=float)
    if p.ndim != 1 or len(p) < 2:
        raise ValueError(
            f"prices must be a 1-D series of at least two values, "
            f"got shape {p.shape}")
    if not np.all(np.isfinite(p)) or not np.all(p > 0):
        raise ValueError("prices must be finite and positive")
    return np.log(p[1:] / p[:-1])


def block_bootstrap_paths(
    returns, n_paths, path_len, block_len=21, S0=100.0, seed=None
):
    """Price paths from a circular block bootstrap of log returns.

    Blocks of ``block_len`` steps (21 trading days ~= a month) keep
    volatility clustering while mixing regimes. Returns an array of
    shape (n_paths, path_len + 1) starting at S0.
    """
    n_paths, path_len = validate_counts(n_paths, path_len)
    block_len = validate_positive_int("block_len", block_len)
    check_positive("S0", S0)
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValueError(
            f"returns must be a 1-D series, got shape {r.shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns must be finite")
    n = len(r)
    if n < block_len:
        raise ValueError(f"need at least block_len={block_len} returns, got {n}")
    rng = np.random.default_rng(seed)

    n_blocks = int(np.ceil(path_len / block_len))
    # Random block start indices; modulo n implements circular wrapping.
    starts = rng.integers(0, n, size=(n_paths, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n  # (n_paths, n_blocks, block_len)
    blocks = r[idx]  # (n_paths, n_blocks, block_len)
    sampled = blocks.reshape(n_paths, n_blocks * block_len)[:, :path_len]

    S = np.empty((n_paths, path_len + 1))
    S[:, 0] = S0
    S[:, 1:] = S0 * np.exp(np.cumsum(sampled, axis=1))
    return S
