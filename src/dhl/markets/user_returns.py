"""Bring your own returns: load a user CSV into the evaluation paths.

The committed market data covers a fixed set of tickers. This module
lets anyone run the same block-bootstrap scenario generation on their
own return history instead, with validation strict enough that a bad
file fails loudly at load time rather than quietly distorting paths.

File format (see ``data/example_user_returns.csv``)::

    date,return
    2024-01-02,0.0123
    2024-01-03,-0.0041

Rules, all enforced with a line number in the error:

- The header is exactly the two columns ``date`` and ``return``
  (either order, case-insensitive, surrounding spaces ignored).
  Missing, extra, or duplicated columns are rejected.
- Each row has exactly two fields. Blank lines are rejected.
- Dates are ISO ``YYYY-MM-DD``, strictly increasing, with no
  duplicates. Out-of-order rows are rejected, never re-sorted, so a
  shuffled file cannot pass as a clean history.
- Returns are plain decimal simple returns: ``0.0123`` means up
  1.23 percent that day, ``-0.0041`` means down 0.41 percent. Percent
  signs and thousands separators are rejected. Every return must be
  finite and greater than -1, since a simple return of -1 or below
  means the asset lost everything or more, which no price path here
  can represent.
- At least one data row is required.

Loaded returns feed the existing evaluation path unchanged:
:func:`user_bootstrap_paths` converts simple returns to log returns
and hands them to :func:`dhl.markets.real.block_bootstrap_paths`, the
same generator the committed SPY history uses. Allocation stays
across the asset and cash only, with no derivatives, exactly as in
the rest of the project.

Command line::

    python -m dhl.markets.user_returns data/example_user_returns.csv
    python -m dhl.markets.user_returns my_returns.csv --paths 2000 \
        --horizon 63 --block-len 21 --seed 7

The first form prints a summary of the file. The second also runs
the block bootstrap and prints terminal wealth percentiles for a
fully invested position starting at 100, so a user can sanity check
their history before wiring it into a fuller experiment.
"""

import argparse
import csv
import datetime
import math
import sys
from dataclasses import dataclass

import numpy as np

from dhl.markets.real import block_bootstrap_paths

EXPECTED_COLUMNS = ("date", "return")


class ReturnsCsvError(ValueError):
    """A user returns CSV failed validation. The message says where."""


@dataclass(frozen=True)
class UserReturns:
    """A validated user return history.

    ``dates`` is a tuple of ``datetime.date`` in increasing order and
    ``returns`` is the matching float array of decimal simple
    returns, each finite and greater than -1.
    """

    dates: tuple
    returns: np.ndarray

    def __len__(self):
        return len(self.dates)

    @property
    def log_returns(self):
        """Log returns, the form ``block_bootstrap_paths`` consumes."""
        return np.log1p(self.returns)

    def summary(self):
        """Plain summary statistics for the loaded history."""
        r = self.returns
        growth = float(np.prod(1.0 + r))
        return {
            "rows": len(r),
            "start": self.dates[0].isoformat(),
            "end": self.dates[-1].isoformat(),
            "mean_return": float(r.mean()),
            "std_return": float(r.std(ddof=1)) if len(r) > 1 else 0.0,
            "best_return": float(r.max()),
            "worst_return": float(r.min()),
            "growth_of_100": 100.0 * growth,
        }


def _parse_date(text, line_no):
    if len(text) != 10:
        raise ReturnsCsvError(
            f"line {line_no}: date {text!r} is not in YYYY-MM-DD form")
    try:
        return datetime.date.fromisoformat(text)
    except ValueError:
        raise ReturnsCsvError(
            f"line {line_no}: date {text!r} is not a valid date "
            f"in YYYY-MM-DD form") from None


def _parse_return(text, line_no):
    if not text:
        raise ReturnsCsvError(f"line {line_no}: return is empty")
    if "%" in text or "," in text:
        raise ReturnsCsvError(
            f"line {line_no}: return {text!r} must be a plain decimal "
            f"like 0.0123 for up 1.23 percent, with no percent sign "
            f"or thousands separator")
    try:
        value = float(text)
    except ValueError:
        raise ReturnsCsvError(
            f"line {line_no}: return {text!r} is not a number") from None
    if not math.isfinite(value):
        raise ReturnsCsvError(
            f"line {line_no}: return {text!r} is not finite")
    if value <= -1.0:
        raise ReturnsCsvError(
            f"line {line_no}: return {value} must be greater than -1; "
            f"a simple return of -1 or below means the asset lost "
            f"everything or more")
    return value


def load_user_returns_csv(path):
    """Load and strictly validate a bring-your-own returns CSV.

    Returns a :class:`UserReturns`. Raises :class:`ReturnsCsvError`
    (a ``ValueError``) naming the offending line for any format
    problem, and ``FileNotFoundError`` if ``path`` does not exist.
    """
    dates = []
    returns = []
    seen = set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ReturnsCsvError(
                "file is empty; expected a header row "
                "'date,return' followed by data rows") from None
        columns = [c.strip().lower() for c in header]
        if sorted(columns) != sorted(EXPECTED_COLUMNS):
            raise ReturnsCsvError(
                f"line 1: header must be exactly the columns "
                f"'date' and 'return', got {header!r}")
        date_idx = columns.index("date")
        return_idx = columns.index("return")

        for line_no, row in enumerate(reader, start=2):
            if not row or all(not field.strip() for field in row):
                raise ReturnsCsvError(
                    f"line {line_no}: blank line; remove it or "
                    f"fill in a date and return")
            if len(row) != 2:
                raise ReturnsCsvError(
                    f"line {line_no}: expected exactly 2 fields "
                    f"(date, return), got {len(row)}: {row!r}")
            day = _parse_date(row[date_idx].strip(), line_no)
            value = _parse_return(row[return_idx].strip(), line_no)
            if day in seen:
                raise ReturnsCsvError(
                    f"line {line_no}: duplicate date "
                    f"{day.isoformat()}; each date may appear once")
            if dates and day < dates[-1]:
                raise ReturnsCsvError(
                    f"line {line_no}: date {day.isoformat()} is "
                    f"before the previous date "
                    f"{dates[-1].isoformat()}; rows must be sorted "
                    f"oldest first")
            seen.add(day)
            dates.append(day)
            returns.append(value)

    if not dates:
        raise ReturnsCsvError(
            "no data rows; expected at least one 'YYYY-MM-DD,return' "
            "row below the header")
    return UserReturns(
        dates=tuple(dates),
        returns=np.asarray(returns, dtype=float),
    )


def user_bootstrap_paths(series, n_paths, path_len, block_len=21,
                         S0=100.0, seed=None):
    """Block-bootstrap price paths from a validated user history.

    Thin wrapper over the existing generator: simple returns become
    log returns and ``block_bootstrap_paths`` does the resampling, so
    user data gets the identical scenario treatment as the committed
    SPY history. Raises ``ValueError`` when the history is shorter
    than ``block_len``.
    """
    return block_bootstrap_paths(
        series.log_returns, n_paths=n_paths, path_len=path_len,
        block_len=block_len, S0=S0, seed=seed)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m dhl.markets.user_returns",
        description="Validate a bring-your-own returns CSV and, "
                    "optionally, block-bootstrap price paths from it.")
    parser.add_argument("csv_path",
                        help="CSV with date,return columns; returns "
                             "are decimal simple returns")
    parser.add_argument("--paths", type=int, default=0,
                        help="bootstrap paths to generate (default 0: "
                             "summary only)")
    parser.add_argument("--horizon", type=int, default=63,
                        help="steps per bootstrap path (default 63)")
    parser.add_argument("--block-len", type=int, default=21,
                        help="bootstrap block length (default 21)")
    parser.add_argument("--seed", type=int, default=None,
                        help="bootstrap seed for reproducibility")
    args = parser.parse_args(argv)

    try:
        series = load_user_returns_csv(args.csv_path)
    except (ReturnsCsvError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    s = series.summary()
    print(f"rows: {s['rows']}  ({s['start']} to {s['end']})")
    print(f"mean daily return: {s['mean_return']:+.4%}")
    print(f"daily return std:  {s['std_return']:.4%}")
    print(f"best day: {s['best_return']:+.4%}  "
          f"worst day: {s['worst_return']:+.4%}")
    print(f"growth of 100 over the file: {s['growth_of_100']:.2f}")

    if args.paths > 0:
        try:
            paths = user_bootstrap_paths(
                series, n_paths=args.paths, path_len=args.horizon,
                block_len=args.block_len, seed=args.seed)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        terminal = paths[:, -1]
        pct = np.percentile(terminal, [5, 25, 50, 75, 95])
        print(f"bootstrap: {args.paths} paths, horizon "
              f"{args.horizon}, block length {args.block_len}")
        print("terminal wealth from 100, fully invested: "
              f"mean {terminal.mean():.2f}, "
              f"5th {pct[0]:.2f}, 25th {pct[1]:.2f}, "
              f"median {pct[2]:.2f}, 75th {pct[3]:.2f}, "
              f"95th {pct[4]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
