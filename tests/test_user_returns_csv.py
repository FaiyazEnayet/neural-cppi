"""Tests for bring-your-own returns CSV loading and validation."""

import datetime
import os

import numpy as np
import pytest

from dhl.markets import (
    ReturnsCsvError,
    load_user_returns_csv,
    user_bootstrap_paths,
)
from dhl.markets.user_returns import main

EXAMPLE = os.path.join(
    os.path.dirname(__file__), "..", "data", "example_user_returns.csv")


def write_csv(tmp_path, text):
    path = tmp_path / "returns.csv"
    path.write_text(text)
    return str(path)


def test_loads_valid_file(tmp_path):
    path = write_csv(
        tmp_path,
        "date,return\n2024-01-02,0.0123\n2024-01-03,-0.0041\n"
        "2024-01-04,0\n")
    series = load_user_returns_csv(path)
    assert len(series) == 3
    assert series.dates[0] == datetime.date(2024, 1, 2)
    assert np.allclose(series.returns, [0.0123, -0.0041, 0.0])
    assert np.allclose(series.log_returns,
                       np.log1p([0.0123, -0.0041, 0.0]))


def test_header_order_case_and_spaces(tmp_path):
    path = write_csv(
        tmp_path, " Return , DATE \n0.01,2024-01-02\n-0.02,2024-01-03\n")
    series = load_user_returns_csv(path)
    assert np.allclose(series.returns, [0.01, -0.02])


def test_bom_and_crlf(tmp_path):
    path = tmp_path / "returns.csv"
    path.write_bytes(
        b"\xef\xbb\xbfdate,return\r\n2024-01-02,0.01\r\n")
    assert len(load_user_returns_csv(str(path))) == 1


def test_example_file_loads_and_bootstraps():
    series = load_user_returns_csv(EXAMPLE)
    assert len(series) == 63
    paths = user_bootstrap_paths(series, n_paths=200, path_len=21,
                                 block_len=21, seed=7)
    assert paths.shape == (200, 22)
    assert np.all(paths[:, 0] == 100.0)
    assert np.all(paths > 0)
    again = user_bootstrap_paths(series, n_paths=200, path_len=21,
                                 block_len=21, seed=7)
    assert np.array_equal(paths, again)


def test_summary(tmp_path):
    path = write_csv(
        tmp_path, "date,return\n2024-01-02,0.10\n2024-01-03,-0.10\n")
    s = load_user_returns_csv(path).summary()
    assert s["rows"] == 2
    assert s["start"] == "2024-01-02" and s["end"] == "2024-01-03"
    assert s["growth_of_100"] == pytest.approx(99.0)
    assert s["best_return"] == 0.10 and s["worst_return"] == -0.10


@pytest.mark.parametrize("text,match", [
    ("", "empty"),
    ("date,return\n", "no data rows"),
    ("day,return\n2024-01-02,0.01\n", "header must be exactly"),
    ("date,return,close\n2024-01-02,0.01,100\n", "header must be exactly"),
    ("date,date\n2024-01-02,2024-01-03\n", "header must be exactly"),
    ("date,return\n2024-01-02\n", "exactly 2 fields"),
    ("date,return\n2024-01-02,0.01,extra\n", "exactly 2 fields"),
    ("date,return\n2024-01-02,0.01\n\n2024-01-03,0.02\n", "blank line"),
    ("date,return\n01/02/2024,0.01\n", "YYYY-MM-DD form"),
    ("date,return\n2024-13-02,0.01\n", "not a valid date"),
    ("date,return\n2024-01-02,\n", "return is empty"),
    ("date,return\n2024-01-02,abc\n", "is not a number"),
    ("date,return\n2024-01-02,1.23%\n", "plain decimal"),
    ("date,return\n2024-01-02,nan\n", "not finite"),
    ("date,return\n2024-01-02,inf\n", "not finite"),
    ("date,return\n2024-01-02,-1\n", "greater than -1"),
    ("date,return\n2024-01-02,-1.5\n", "greater than -1"),
    ("date,return\n2024-01-02,0.01\n2024-01-02,0.02\n", "duplicate date"),
    ("date,return\n2024-01-03,0.01\n2024-01-02,0.02\n", "sorted"),
])
def test_rejects_bad_files(tmp_path, text, match):
    with pytest.raises(ReturnsCsvError, match=match):
        load_user_returns_csv(write_csv(tmp_path, text))


def test_error_names_the_line(tmp_path):
    path = write_csv(
        tmp_path,
        "date,return\n2024-01-02,0.01\n2024-01-03,0.02\n"
        "2024-01-04,-2\n")
    with pytest.raises(ReturnsCsvError, match="line 4"):
        load_user_returns_csv(path)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_user_returns_csv("no_such_returns_file.csv")


def test_bootstrap_needs_block_len_history(tmp_path):
    path = write_csv(tmp_path, "date,return\n2024-01-02,0.01\n")
    series = load_user_returns_csv(path)
    with pytest.raises(ValueError, match="block_len"):
        user_bootstrap_paths(series, n_paths=10, path_len=21,
                             block_len=21, seed=0)


def test_cli_summary_and_bootstrap(capsys):
    assert main([EXAMPLE, "--paths", "100", "--horizon", "21",
                 "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert "rows: 63" in out
    assert "terminal wealth from 100" in out


def test_cli_reports_bad_file(tmp_path, capsys):
    path = write_csv(tmp_path, "date,return\n2024-01-02,-1\n")
    assert main([path]) == 2
    assert "greater than -1" in capsys.readouterr().err
