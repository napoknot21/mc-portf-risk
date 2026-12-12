import os

import pytest
from polars.testing import assert_frame_equal

import src.download as download
from src.download import validate_price_dataframe, ensure_data_available, read_price_file

from conftest import make_prices


def test_valid_prices_have_no_problem (prices) :
    assert validate_price_dataframe(prices, min_rows=252) == []


def test_validation_problems (prices) :

    assert validate_price_dataframe(None) == ["no data (empty file or empty table)"]
    assert "missing tickers" in validate_price_dataframe(prices.drop("GLD"))[0]
    assert "rows" in validate_price_dataframe(prices.head(10), min_rows=252)[0]
    assert "duplicated dates" in validate_price_dataframe(prices.vstack(prices.head(1)), min_rows=252)
    assert "non-positive" in validate_price_dataframe(prices.with_columns(SPY=-prices["SPY"]), min_rows=252)[0]


@pytest.fixture
def no_network (monkeypatch) :
    """Replace the yfinance download by synthetic prices, and count the calls."""
    calls = []

    def fake_download () :
        calls.append(1)
        return make_prices(seed=3)

    monkeypatch.setattr(download, "download_prices", fake_download)
    return calls


def paths (tmp_path) :
    return str(tmp_path / "data.csv"), str(tmp_path / "data.xlsx")


def test_valid_csv_is_used_and_xlsx_rebuilt (tmp_path, prices, no_network) :

    csv_path, excel_path = paths(tmp_path)
    prices.write_csv(csv_path)

    assert ensure_data_available(dir_abs_path=str(tmp_path))
    assert no_network == []
    # Excel keeps ~15 significant digits: same data up to rounding
    assert_frame_equal(read_price_file(excel_path), read_price_file(csv_path), check_exact=False, rel_tol=1e-12)


def test_csv_rebuilt_from_valid_xlsx (tmp_path, prices, no_network) :

    csv_path, excel_path = paths(tmp_path)
    prices.write_excel(excel_path)
    open(csv_path, "w").close()                                         # empty csv

    assert ensure_data_available(dir_abs_path=str(tmp_path))
    assert no_network == []
    assert read_price_file(csv_path).height == prices.height


def test_download_when_nothing_is_valid (tmp_path, no_network) :

    assert ensure_data_available(dir_abs_path=str(tmp_path))
    assert no_network == [1]
    assert all(os.path.exists(path) for path in paths(tmp_path))


def test_force_download_ignores_valid_files (tmp_path, prices, no_network) :

    prices.write_csv(paths(tmp_path)[0])

    assert ensure_data_available(force_download=True, dir_abs_path=str(tmp_path))
    assert no_network == [1]
