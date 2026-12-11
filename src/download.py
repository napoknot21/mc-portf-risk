from __future__ import annotations

import os
import polars as pl

from typing import Optional, Dict, List

from src.config import (
    DATA_DIRECTORY_ABS_PATH, DATA_CSV_FILENAME, DATA_EXCEL_FILENAME,
    DATA_DATE_COLUMN_NAME, DATA_TICKERS, DATA_START_DATE, DATA_END_DATE,
    DATA_MIN_ROWS, DATA_SCHEMA_OVERRIDES,
)


def validate_price_dataframe (

        dataframe : Optional[pl.DataFrame] = None,

        tickers : Optional[List[str]] = None,
        min_rows : Optional[int] = None,
        date_column_name : str = DATA_DATE_COLUMN_NAME

    ) -> List[str] :
    """
    Check that a price DataFrame is usable by the pipeline.

    Returns:
        List[str] : the problems found (an empty list means the data is valid)
    """
    tickers = DATA_TICKERS if tickers is None else tickers
    min_rows = DATA_MIN_ROWS if min_rows is None else min_rows

    if dataframe is None or dataframe.is_empty() :
        return ["no data (empty file or empty table)"]

    problems = []

    if date_column_name not in dataframe.columns :
        problems.append(f"missing '{date_column_name}' column")

    missing_tickers = [ticker for ticker in tickers if ticker not in dataframe.columns]

    if missing_tickers :
        problems.append(f"missing tickers: {missing_tickers}")

    if dataframe.height < min_rows :
        problems.append(f"only {dataframe.height} rows, at least {min_rows} needed")

    # Value checks only make sense once the structure is right
    if problems :
        return problems

    if dataframe[date_column_name].is_duplicated().any() :
        problems.append("duplicated dates")

    null_counts = {ticker : dataframe[ticker].null_count() for ticker in tickers}
    null_counts = {ticker : count for ticker, count in null_counts.items() if count > 0}

    if null_counts :
        problems.append(f"missing prices: {null_counts}")

    non_positive = [ticker for ticker in tickers if (dataframe[ticker] <= 0).any()]

    if non_positive :
        problems.append(f"non-positive prices for: {non_positive}")

    return problems


def read_price_file (

        file_path : str,
        schema_overrides : Optional[Dict] = None

    ) -> Optional[pl.DataFrame] :
    """
    Read a CSV or XLSX price file. Returns None if it is missing, empty or unreadable.
    """
    schema_overrides = DATA_SCHEMA_OVERRIDES if schema_overrides is None else schema_overrides

    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0 :
        return None

    try :

        if file_path.endswith(".csv") :
            dataframe = pl.read_csv(file_path, schema_overrides=schema_overrides)

        elif file_path.endswith(".xlsx") :
            dataframe = pl.read_excel(file_path).cast(
                {column : dtype for column, dtype in schema_overrides.items()}, strict=False
            )

        else :

            print(f"[-] Unsupported data file format: {file_path}")
            return None

    except Exception as error :

        print(f"[-] Could not read {file_path}: {error}")
        return None

    return dataframe.sort(DATA_DATE_COLUMN_NAME) if DATA_DATE_COLUMN_NAME in dataframe.columns else dataframe


def download_prices (

        tickers : Optional[List[str]] = None,
        start_date : Optional[str] = None,
        end_date : Optional[str] = DATA_END_DATE,

        date_column_name : str = DATA_DATE_COLUMN_NAME

    ) -> Optional[pl.DataFrame] :
    """
    Download daily adjusted close prices from yfinance.
    Columns: Date, then one column per ticker (same order as `tickers`).
    """
    tickers = DATA_TICKERS if tickers is None else tickers
    start_date = DATA_START_DATE if start_date is None else start_date

    try :
        import yfinance as yf   # only needed when we actually download

    except ImportError :

        print("[-] yfinance is not installed: pip install -r requirements.txt")
        return None

    print(f"[*] Downloading {tickers} from {start_date} to {end_date or 'today'}...")

    try :
        raw = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)

    except Exception as error :

        print(f"[-] Download failed: {error}")
        return None

    if raw is None or raw.empty :

        print("[-] yfinance returned no data.")
        return None

    close = raw["Close"]

    dataframe = pl.DataFrame({

        date_column_name : [timestamp.date() for timestamp in close.index],
        **{ticker : close[ticker].to_numpy(dtype=float) for ticker in tickers if ticker in close.columns},

    })

    # NaN -> null, then drop the days where at least one ticker has no price
    dataframe = dataframe.fill_nan(None)
    n_rows = dataframe.height
    dataframe = dataframe.drop_nulls()

    if dataframe.height < n_rows :
        print(f"[*] Dropped {n_rows - dataframe.height} days with missing prices.")

    return dataframe.sort(date_column_name)


def save_price_data (

        dataframe : pl.DataFrame,

        dir_abs_path : Optional[str] = None,
        csv_filename : Optional[str] = None,
        excel_filename : Optional[str] = None

    ) -> None :
    """
    Write the prices to both the CSV and the XLSX file.
    """
    dir_abs_path = DATA_DIRECTORY_ABS_PATH if dir_abs_path is None else dir_abs_path
    csv_filename = DATA_CSV_FILENAME if csv_filename is None else csv_filename
    excel_filename = DATA_EXCEL_FILENAME if excel_filename is None else excel_filename

    os.makedirs(dir_abs_path, exist_ok=True)

    csv_path = os.path.join(dir_abs_path, csv_filename)
    excel_path = os.path.join(dir_abs_path, excel_filename)

    dataframe.write_csv(csv_path)
    dataframe.write_excel(excel_path)

    print(f"[+] Saved {dataframe.height} rows to {csv_path} and {excel_path}")

    return None


def ensure_data_available (

        force_download : bool = False,

        dir_abs_path : Optional[str] = None,
        csv_filename : Optional[str] = None,
        excel_filename : Optional[str] = None

    ) -> bool :
    """
    Make sure a valid price file exists, in this order:

        1. valid CSV                 -> use it (and rebuild the XLSX if it is missing or invalid)
        2. invalid CSV, valid XLSX   -> rebuild the CSV from the XLSX
        3. nothing valid             -> download from yfinance and write both files

    Returns:
        bool : True if valid data is available afterwards
    """
    dir_abs_path = DATA_DIRECTORY_ABS_PATH if dir_abs_path is None else dir_abs_path
    csv_filename = DATA_CSV_FILENAME if csv_filename is None else csv_filename
    excel_filename = DATA_EXCEL_FILENAME if excel_filename is None else excel_filename

    csv_path = os.path.join(dir_abs_path, csv_filename)
    excel_path = os.path.join(dir_abs_path, excel_filename)

    if not force_download :

        csv_df = read_price_file(csv_path)
        csv_problems = validate_price_dataframe(csv_df)

        excel_df = read_price_file(excel_path)
        excel_problems = validate_price_dataframe(excel_df)

        if not csv_problems :

            if excel_problems :

                print(f"[*] {excel_filename} invalid ({'; '.join(excel_problems)}): rebuilding it from {csv_filename}.")
                csv_df.write_excel(excel_path)

            print(f"[+] Using local data: {csv_path} ({csv_df.height} rows)")
            return True

        print(f"[*] {csv_filename} invalid: {'; '.join(csv_problems)}")

        if not excel_problems :

            print(f"[*] Rebuilding {csv_filename} from {excel_filename}.")
            excel_df.write_csv(csv_path)
            return True

        print(f"[*] {excel_filename} invalid: {'; '.join(excel_problems)}")

    downloaded = download_prices()
    problems = validate_price_dataframe(downloaded)

    if problems :

        print(f"[-] Downloaded data is invalid: {'; '.join(problems)}")
        return False

    save_price_data(downloaded, dir_abs_path, csv_filename, excel_filename)

    return True
