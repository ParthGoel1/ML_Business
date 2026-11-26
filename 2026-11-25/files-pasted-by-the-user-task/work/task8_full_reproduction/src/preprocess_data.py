"""Inspect French multi-table CSV files, clean selected returns, and validate."""

import csv
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MISSING_SENTINELS = [-99.99, -999.0]
FACTOR_NAMES = {
    "Mkt-RF": "market_excess_return",
    "SMB": "size_factor_return",
    "HML": "value_factor_return",
    "RF": "risk_free_rate",
}


def inspect_tables(path):
    """Find CSV headers and consecutive dated rows; never use fixed skiprows."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    tables = []
    for header_index, line in enumerate(lines):
        fields = next(csv.reader([line]))
        if not fields or fields[0].strip() or len(fields) < 2:
            continue
        columns = [field.strip() for field in fields[1:]]
        if len(set(columns)) != len(columns) or any(not name for name in columns):
            raise ValueError(f"Invalid or duplicate column names at {path.name}:{header_index + 1}")
        start = header_index + 1
        end = start
        records = []
        while end < len(lines) and lines[end].strip():
            record = [field.strip() for field in next(csv.reader([lines[end]]))]
            if not re.fullmatch(r"\d{4}|\d{6}|\d{8}", record[0]):
                raise ValueError(f"Unexpected row inside table at {path.name}:{end + 1}")
            if len(record) != len(columns) + 1:
                raise ValueError(f"Wrong field count at {path.name}:{end + 1}")
            records.append(record)
            end += 1
        if not records:
            raise ValueError(f"Empty table at {path.name}:{header_index + 1}")
        widths = {len(row[0]) for row in records}
        if len(widths) != 1:
            raise ValueError(f"Mixed date frequencies at {path.name}:{header_index + 1}")
        width = widths.pop()
        previous = next((s.strip() for s in reversed(lines[:header_index]) if s.strip()), "")
        factor_titles = {6: "Monthly research factors", 8: "Daily research factors"}
        title = factor_titles[width] if columns == list(FACTOR_NAMES) and width in factor_titles else previous
        tables.append({
            "title": title,
            "header_line": header_index + 1,
            "first_data_line": start + 1,
            "last_data_line": end,
            "date_digits": width,
            "first_date": records[0][0],
            "last_date": records[-1][0],
            "rows": len(records),
            "columns": columns,
            "records": records,
        })
    if not tables:
        raise ValueError(f"No dated tables found in {path}")
    return lines, tables


def select_table(tables, title, date_digits, expected_columns=None):
    matches = [table for table in tables if table["title"] == title and table["date_digits"] == date_digits]
    if len(matches) != 1:
        raise ValueError(f"Expected one {title!r} table, found {len(matches)}")
    table = matches[0]
    if expected_columns is not None and table["columns"] != expected_columns:
        raise ValueError(f"Unexpected columns in {title}: {table['columns']}")
    return table


def numeric_table(table):
    """Keep original percentage values here for independent unit validation."""
    frame = pd.DataFrame(table["records"], columns=["date", *table["columns"]])
    frame = frame.set_index("date")
    return frame.apply(pd.to_numeric, errors="raise").astype("float64")


def clean_returns(table):
    raw = numeric_table(table)
    date_format = "%Y%m" if table["date_digits"] == 6 else "%Y%m%d"
    dates = pd.to_datetime(raw.index, format=date_format, errors="raise")
    if table["date_digits"] == 6:
        # Month-end labels represent the entire return month, not availability dates.
        dates = dates.to_period("M").to_timestamp("M")
    if dates.has_duplicates:
        raise ValueError(f"Duplicate dates in {table['title']}")
    cleaned = raw.replace(MISSING_SENTINELS, np.nan) / 100.0
    cleaned.index = pd.DatetimeIndex(dates, name="date")
    cleaned = cleaned.sort_index()
    if not np.isfinite(cleaned.to_numpy()[~cleaned.isna().to_numpy()]).all():
        raise ValueError(f"Infinite numeric observations in {table['title']}")
    return raw, cleaned


def validate_conversion(raw, cleaned, monthly, rename=None):
    """Check every source cell plus retain a readable sample audit."""
    rename = rename or {}
    samples = []
    locations = {(row, column) for row in [0, len(raw) // 2, len(raw) - 1] for column in [0, len(raw.columns) - 1]}
    sentinel_positions = np.argwhere(raw.isin(MISSING_SENTINELS).to_numpy())
    if len(sentinel_positions):
        locations.add(tuple(int(value) for value in sentinel_positions[0]))
    for column in raw.columns:
        expected = raw[column].replace(MISSING_SENTINELS, np.nan).to_numpy() / 100
        index = pd.to_datetime(raw.index, format="%Y%m" if monthly else "%Y%m%d")
        if monthly:
            index = index.to_period("M").to_timestamp("M")
        actual = cleaned.loc[index, rename.get(column, column)].to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True)
    for row, col in sorted(locations):
        label = raw.index[row]
        date = pd.to_datetime(label, format="%Y%m" if monthly else "%Y%m%d")
        if monthly:
            date = date.to_period("M").to_timestamp("M")
        column = raw.columns[col]
        value = cleaned.loc[date, rename.get(column, column)]
        samples.append({"raw_date": label, "date": date.strftime("%Y-%m-%d"), "column": column,
                        "raw_percent": float(raw.iloc[row, col]),
                        "processed_decimal": None if pd.isna(value) else float(value)})
    return samples


def summarize(frame, name, monthly, long_only_columns, output_directory=RESULTS):
    """Flag extremes for investigation without modifying observations."""
    threshold = 0.50 if monthly else 0.20
    flags = []
    for column in frame:
        for date, value in frame.loc[frame[column].abs() > threshold, column].items():
            flags.append({"dataset": name, "date": date.strftime("%Y-%m-%d"), "column": column,
                          "return_decimal": value, "reason": f"absolute return > {threshold:.0%}"})
        if column in long_only_columns:
            for date, value in frame.loc[frame[column] < -1, column].items():
                flags.append({"dataset": name, "date": date.strftime("%Y-%m-%d"), "column": column,
                              "return_decimal": value, "reason": "long-only total return below -100%"})
    missing_months = []
    if monthly:
        expected = pd.period_range(frame.index.min(), frame.index.max(), freq="M")
        missing_months = expected.difference(frame.index.to_period("M")).astype(str).tolist()
    summary = {
        "rows": len(frame), "data_columns": len(frame.columns), "csv_columns_including_date": len(frame.columns) + 1,
        "earliest_date": frame.index.min().strftime("%Y-%m-%d"),
        "latest_date": frame.index.max().strftime("%Y-%m-%d"),
        "index_dtype": str(frame.index.dtype), "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing_by_column": frame.isna().sum().astype(int).to_dict(),
        "missing_total": int(frame.isna().sum().sum()),
        "duplicate_dates": int(frame.index.duplicated().sum()), "chronologically_sorted": frame.index.is_monotonic_increasing,
        "minimum_return": float(frame.min().min()), "maximum_return": float(frame.max().max()),
        "missing_calendar_months": missing_months,
        "all_missing_rows": int(frame.isna().all(axis=1).sum()),
        "flagged_observations": len(flags),
        "long_only_returns_below_minus_one": int((frame[list(long_only_columns)] < -1).sum().sum()),
        "weekend_rows": int((frame.index.day_of_week >= 5).sum()) if not monthly else None,
    }
    stats = pd.DataFrame({"dtype": frame.dtypes.astype(str), "missing": frame.isna().sum(),
                          "minimum": frame.min(), "maximum": frame.max(), "mean": frame.mean(),
                          "std": frame.std(), "valid_observations": frame.count()})
    stats.index.name = "column"
    stats.to_csv(output_directory / f"{name}_column_statistics.csv")
    return summary, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-factors-only", action="store_true", help="Process the new daily factors without rewriting Task 1 outputs")
    args = parser.parse_args()
    if args.daily_factors_only:
        preprocess_daily_factors()
        return
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    specifications = [
        ("49_Industry_Portfolios.csv", "Average Value Weighted Returns -- Monthly", 6, "industry_returns_monthly"),
        ("49_Industry_Portfolios_Daily.csv", "Average Value Weighted Returns -- Daily", 8, "industry_returns_daily"),
        ("F-F_Research_Data_Factors.csv", "Monthly research factors", 6, "market_factors_monthly"),
    ]
    inspection = {}
    report = {"datasets": {}, "unit_checks": {}, "source_sha256": {}}
    frames = {}
    all_flags = []
    for filename, title, digits, output_name in specifications:
        path = RAW / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {path.name}; run python src/download_data.py first")
        lines, tables = inspect_tables(path)
        inspection[filename] = {
            "introductory_lines": lines[:tables[0]["header_line"] - 1],
            "tables": [{key: value for key, value in table.items() if key != "records"} for table in tables],
            "footer": lines[-1],
        }
        expected_columns = list(FACTOR_NAMES) if output_name == "market_factors_monthly" else None
        selected = select_table(tables, title, digits, expected_columns)
        if expected_columns is None and len(selected["columns"]) != 49:
            raise ValueError(f"Expected 49 industries, found {len(selected['columns'])}")
        raw, frame = clean_returns(selected)
        rename = FACTOR_NAMES if expected_columns is not None else {}
        frame = frame.rename(columns=rename)
        if rename:
            frame["market_return"] = frame["market_excess_return"] + frame["risk_free_rate"]
        report["unit_checks"][output_name] = validate_conversion(raw, frame, digits == 6, rename)
        long_only = ["market_return", "risk_free_rate"] if rename else list(frame.columns)
        summary, flags = summarize(frame, output_name, digits == 6, long_only)
        summary["raw_sentinel_counts"] = {str(s): int((raw == s).sum().sum()) for s in MISSING_SENTINELS}
        report["datasets"][output_name] = summary
        report["source_sha256"][filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        frame.to_csv(PROCESSED / f"{output_name}.csv", date_format="%Y-%m-%d", float_format="%.8f", na_rep="")
        # Validate persisted values too, not only the in-memory transformation.
        reloaded = pd.read_csv(PROCESSED / f"{output_name}.csv", index_col="date", parse_dates=["date"])
        pd.testing.assert_frame_equal(frame, reloaded, check_freq=False, check_dtype=False, atol=1e-12, rtol=0)
        frames[output_name] = frame
        all_flags.extend(flags)
        print(f"{output_name}: {len(frame):,} rows x {len(frame.columns)} data columns; "
              f"{summary['earliest_date']} to {summary['latest_date']}; "
              f"missing={summary['missing_total']:,}; flags={len(flags)}")
    monthly = frames["industry_returns_monthly"]
    daily = frames["industry_returns_daily"]
    factors = frames["market_factors_monthly"]
    if list(monthly.columns) != list(daily.columns):
        raise ValueError("Monthly and daily industry columns differ")
    common = monthly.index.intersection(factors.index)
    report["common_monthly_coverage"] = {
        "rows": len(common), "earliest_date": common.min().strftime("%Y-%m-%d") if len(common) else None,
        "latest_date": common.max().strftime("%Y-%m-%d") if len(common) else None,
        "industry_only_dates": monthly.index.difference(factors.index).strftime("%Y-%m-%d").tolist(),
        "factor_only_dates": factors.index.difference(monthly.index).strftime("%Y-%m-%d").tolist(),
    }
    report["validation"] = {"all_raw_cells_compared": True, "csv_round_trips_passed": True,
                            "industry_columns_match": True, "flags_retained_without_modification": True}
    report["flag_policy"] = "Absolute returns >50% monthly or >20% daily are review flags, not errors. Long-only total returns below -100% get an additional flag. Factor spreads are not subject to the long-only bound. Historical Saturday trading is retained."
    (RESULTS / "raw_inspection.json").write_text(json.dumps(inspection, indent=2) + "\n")
    (RESULTS / "validation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pd.DataFrame(all_flags, columns=["dataset", "date", "column", "return_decimal", "reason"]).to_csv(RESULTS / "suspicious_observations.csv", index=False)
    print(f"Validation passed. Common monthly coverage: {len(common):,} months.")
    preprocess_daily_factors()


def preprocess_daily_factors():
    """Reuse the inspected-table parser and validation for the fourth source."""
    output = RESULTS / "features"
    output.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = RAW / "F-F_Research_Data_Factors_daily.csv"
    lines, tables = inspect_tables(path)
    table = select_table(tables, "Daily research factors", 8, list(FACTOR_NAMES))
    raw, frame = clean_returns(table)
    frame = frame.rename(columns=FACTOR_NAMES)
    frame["market_return"] = frame.market_excess_return + frame.risk_free_rate
    samples = validate_conversion(raw, frame, False, FACTOR_NAMES)
    summary, flags = summarize(frame, "market_factors_daily", False, ["market_return", "risk_free_rate"], output)
    destination = PROCESSED / "market_factors_daily.csv"
    frame.to_csv(destination, date_format="%Y-%m-%d", float_format="%.8f", na_rep="")
    reloaded = pd.read_csv(destination, index_col="date", parse_dates=["date"])
    pd.testing.assert_frame_equal(frame, reloaded, check_freq=False, check_dtype=False, atol=1e-12, rtol=0)
    industries = pd.read_csv(PROCESSED / "industry_returns_daily.csv", index_col="date", parse_dates=["date"])
    alignment = {}
    for label, left, right in [("full_history", industries, frame), ("1990_2025", industries.loc["1990":"2025"], frame.loc["1990":"2025"])]:
        alignment[label] = {"industry_rows": len(left), "factor_rows": len(right),
                            "common_dates": len(left.index.intersection(right.index)),
                            "industry_only_dates": left.index.difference(right.index).strftime("%Y-%m-%d").tolist(),
                            "factor_only_dates": right.index.difference(left.index).strftime("%Y-%m-%d").tolist()}
    report = {"source": path.name, "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "processed_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
              "introductory_lines": lines[:table["header_line"] - 1],
              "tables": [{k: v for k, v in t.items() if k != "records"} for t in tables],
              "summary": summary, "unit_checks": samples, "alignment": alignment,
              "sentinel_counts": {str(s): int((raw == s).sum().sum()) for s in MISSING_SENTINELS},
              "all_cells_and_csv_roundtrip_validated": True, "flags": flags}
    (output / "daily_factor_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Daily factors: {len(frame):,} rows x {len(frame.columns)} values, {frame.index.min().date()} through {frame.index.max().date()}")
    print("Daily alignment:", alignment)


if __name__ == "__main__":
    main()
