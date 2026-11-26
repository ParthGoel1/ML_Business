from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parents[1] / "outputs" / "sector-rotation"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Task 1 · Financial data inspection and cleaning

The eventual course project will select **5 of 49 US industry portfolios quarterly**.
This notebook covers acquisition, inspection, cleaning, validation and descriptive exploration only.
All available observations are retained. The proposed 1990–2025 modeling period is used only
for the requested descriptive correlation heatmap. No models or investment decisions are implemented.

Sources are the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):
monthly and daily 49-industry portfolios, plus monthly Fama/French research factors.
These industry portfolios are research portfolios, **not directly tradable ETFs**.

Run `python src/download_data.py` and `python src/preprocess_data.py` from the project root first.
Select the project's Python kernel and run all cells in order. The saved outputs describe the downloaded
202609 CRSP release; rerunning against a new snapshot can produce different results.
""")
code("""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from IPython.display import display, Markdown
""")
code("""
ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
assert (ROOT / "src/preprocess_data.py").exists(), "Start from the project root or notebooks directory."
sys.path.insert(0, str(ROOT / "src"))
from preprocess_data import inspect_tables, select_table, clean_returns
RAW, PROCESSED, RESULTS = [ROOT / "data/raw", ROOT / "data/processed", ROOT / "results"]
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_rows", 60)
""")
md("""
## 1. Inspect the original files

These downloads are multi-table text files rather than single rectangular CSVs. Introductory text
identifies the CRSP vintage, portfolio construction and missing-value conventions. CSV headers
have a blank date field and industry abbreviations padded with spaces. The factor header is
`Mkt-RF, SMB, HML, RF`. We inspect the actual content before relying on a parser.
""")
code("""
raw_files = sorted(RAW.glob("*.csv"))
for path in raw_files:
    print(f"\\n{path.name} — first 14 lines")
    for number, line in enumerate(path.read_text().splitlines()[:14], start=1):
        print(f"{number:>3}: {line}")
""")
code("""
inspected = {path.name: inspect_tables(path) for path in raw_files}
table_rows = []
for filename, (lines, tables) in inspected.items():
    for table in tables:
        table_rows.append({"file": filename, **{key: table[key] for key in
            ["title", "header_line", "first_data_line", "last_data_line", "date_digits", "rows", "first_date", "last_date"]}})
display(pd.DataFrame(table_rows))
""")
md("""
The monthly industry file contains monthly and annual value-weighted and equal-weighted returns,
monthly firm counts and average firm size, and annual book-to-market summaries. The daily file
contains two return tables. The factor file contains monthly and annual factors.
Only the monthly/daily **value-weighted** industry tables and monthly factor table enter the outputs.

The table inventory reports **observed one-based line numbers**, not parsing constants.
The parser discovers headers and consumes contiguous date rows until a blank separator.
It checks row widths and date formats and rejects malformed or ambiguous tables.
Monthly dates have six digits (`YYYYMM`), daily dates eight (`YYYYMMDD`), and annual dates four.
""")
code("""
for filename, (lines, tables) in inspected.items():
    first = tables[0]
    end = first["last_data_line"]
    print(f"\\n{filename}: end of first table and next boundary")
    print("\\n".join(f"{i+1}: {lines[i]}" for i in range(end - 1, min(end + 5, len(lines)))))
""")
code("""
industry_tables = inspected["49_Industry_Portfolios.csv"][1]
industry_columns = industry_tables[0]["columns"]
print(f"{len(industry_columns)} industry abbreviations:")
print(", ".join(industry_columns))
""")
md("""
## 2. Weighting and return interpretation

Value-weighted returns give larger firms more influence through market capitalization weights.
Equal-weighted returns give each constituent the same weight at the applicable weighting point,
so small firms have greater relative influence. The two tables share industry labels but are not
interchangeable. The [industry methodology](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html)
describes annual June assignment using SIC classifications.

Raw return numbers are percentages: `2.36` means 2.36%, stored as `0.0236` after cleaning.
The source documents `-99.99` and `-999` as missing values. Replace these **before division by 100**,
and retain the resulting NaNs. Missing data do not mean a zero return.

Monthly dates are labeled with calendar month-end. This is a period label, not an assertion that
the data were available on that date. Daily dates are retained exactly; no resampling or weekday
calendar is imposed. Early source dates include Saturday observations.
""")
code("""
vw_table = select_table(industry_tables, "Average Value Weighted Returns -- Monthly", 6)
ew_table = select_table(industry_tables, "Average Equal Weighted Returns -- Monthly", 6)
_, value_weighted = clean_returns(vw_table)
_, equal_weighted = clean_returns(ew_table)
display(pd.DataFrame({"Agric_value_weighted": value_weighted["Agric"],
                      "Agric_equal_weighted": equal_weighted["Agric"]}).head())
""")
md("""
## 3. Load and validate the processed data

The preprocessing script strips header whitespace, parses dates strictly, rejects duplicate dates,
maps sentinels to NaN, divides returns by 100, and sorts chronologically. It verifies exactly 49
industry columns and identical column ordering between monthly and daily outputs.

Factor names are made explicit: `Mkt-RF → market_excess_return`, `SMB → size_factor_return`,
`HML → value_factor_return`, and `RF → risk_free_rate`. The fifth column is
`market_return = market_excess_return + risk_free_rate`. SMB and HML are factor spreads,
not long-only total portfolio returns. See the [factor definitions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html).
""")
code("""
monthly = pd.read_csv(PROCESSED / "industry_returns_monthly.csv", index_col="date", parse_dates=["date"])
daily = pd.read_csv(PROCESSED / "industry_returns_daily.csv", index_col="date", parse_dates=["date"])
factors = pd.read_csv(PROCESSED / "market_factors_monthly.csv", index_col="date", parse_dates=["date"])
datasets = {"industry_returns_monthly": monthly, "industry_returns_daily": daily, "market_factors_monthly": factors}
report = json.loads((RESULTS / "validation_report.json").read_text())
""")
code("""
coverage = pd.DataFrame([{ "dataset": name, "rows": len(frame), "data_columns": frame.shape[1],
    "first_date": frame.index.min(), "last_date": frame.index.max(),
    "duplicate_dates": frame.index.duplicated().sum(), "missing_cells": frame.isna().sum().sum()}
    for name, frame in datasets.items()]).set_index("dataset")
display(coverage)
for name, frame in datasets.items():
    print(name)
    display(frame.head(3))
""")
code("""
for name, frame in datasets.items():
    print(name, "date dtype:", frame.index.dtype)
    display(frame.dtypes.rename("dtype").to_frame())
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert np.isfinite(frame.to_numpy()[~frame.isna().to_numpy()]).all()
assert monthly.shape[1] == daily.shape[1] == 49
assert monthly.columns.equals(daily.columns)
np.testing.assert_allclose(factors.market_return, factors.market_excess_return + factors.risk_free_rate, atol=1e-12)
""")
code("""
common_dates = monthly.index.intersection(factors.index)
print("Common monthly observations:", len(common_dates), common_dates.min(), common_dates.max())
print("Industry-only dates:", monthly.index.difference(factors.index).tolist())
print("Factor-only dates:", factors.index.difference(monthly.index).tolist())
for name, frame in [("industries", monthly), ("factors", factors)]:
    expected = pd.period_range(frame.index.min(), frame.index.max(), freq="M")
    print(name, "missing calendar months:", expected.difference(frame.index.to_period("M")).tolist())
""")
md("""
### Missing observations and numerical checks

The tables below include **every column**, including columns with no missing values.
Missing early industry histories are retained. Daily data can also have isolated missing observations.
No forward filling, interpolation, clipping or automatic row deletion is performed.
""")
code("""
missing_industries = pd.DataFrame({"monthly_missing": monthly.isna().sum(), "daily_missing": daily.isna().sum(),
                                  "first_monthly_value": monthly.apply(lambda s: s.first_valid_index())})
display(missing_industries)
display(factors.isna().sum().rename("missing").to_frame())
""")
code("""
unit_examples = []
for name, samples in report["unit_checks"].items():
    unit_examples.extend({"dataset": name, **sample} for sample in samples)
display(pd.DataFrame(unit_examples))
print("The script compared every raw cell with its converted equivalent and checked CSV round trips:")
display(report["validation"])
""")
md("""
## 4. Descriptive statistics and review flags

These are per-period simple returns, in decimal units. Statistics omit NaNs column by column;
the count column makes unequal historical coverage visible. Monthly and daily statistics are
kept separate and are not annualized.

Review thresholds are absolute monthly returns above 50% and absolute daily returns above 20%.
They are inspection heuristics, not claims of bad data. Total returns below −100% would receive
an additional flag; this bound does not apply to long-short factor spreads. All flagged observations remain in the datasets.
""")
code("""
display(monthly.describe().T)
display(daily.describe().T)
display(factors.describe().T)
""")
code("""
flags = pd.read_csv(RESULTS / "suspicious_observations.csv")
display(flags.groupby("dataset").size().rename("flag_count").to_frame())
display(flags.sort_values("return_decimal").head(8))
display(flags.sort_values("return_decimal", ascending=False).head(8))
weekend_dates = daily.index[daily.index.day_of_week >= 5]
print("Weekend source rows:", len(weekend_dates), "range:", weekend_dates.min(), weekend_dates.max())
print("Complete flags are saved in results/suspicious_observations.csv.")
""")
md("""
## 5. Historical returns

The following charts show monthly simple returns, not cumulative wealth or a strategy backtest.
The vertical axes display percentages although the stored values remain decimals.
Representative industries are Food (food products), Oil (petroleum and natural gas), Util (utilities),
Banks (banking), and Softw (software). Gaps remain visible where source returns are missing.
""")
code("""
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(factors.index, factors["market_return"], color="#2463a6", linewidth=0.8)
ax.axhline(0, color="black", linewidth=0.5)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set(title="US market monthly total return · complete available history", xlabel="Year", ylabel="Monthly return")
fig.tight_layout()
fig.savefig(RESULTS / "market_returns_monthly.png", dpi=160)
plt.show()
""")
code("""
representative = ["Food", "Oil", "Util", "Banks", "Softw"]
fig, axes = plt.subplots(len(representative), 1, figsize=(13, 11), sharex=True)
for column, ax in zip(representative, axes):
    ax.plot(monthly.index, monthly[column], linewidth=0.7)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel(column)
axes[0].set_title("Representative industries · value-weighted monthly returns")
axes[-1].set_xlabel("Year")
fig.tight_layout()
fig.savefig(RESULTS / "representative_industries_monthly.png", dpi=160)
plt.show()
""")
md("""
## 6. Industry correlation, 1990–2025

This is a descriptive Pearson correlation matrix for January 1990 through December 2025,
inclusive. Restricting this temporary view does not alter the saved datasets. Correlations use
pairwise available observations; the cell below reports coverage and pairwise counts so missingness
cannot silently change the effective sample. Correlation describes historical association only.
""")
code("""
correlation_sample = monthly.loc["1990-01-01":"2025-12-31"]
available = correlation_sample.notna().astype(int)
pairwise_counts = available.T @ available
print("Sample shape:", correlation_sample.shape, "missing cells:", correlation_sample.isna().sum().sum())
print("Pairwise counts:", pairwise_counts.min().min(), "to", pairwise_counts.max().max())
correlation = correlation_sample.corr(min_periods=24)
""")
code("""
fig, ax = plt.subplots(figsize=(16, 14))
sns.heatmap(correlation, vmin=-1, vmax=1, center=0, cmap="vlag", square=True,
            xticklabels=1, yticklabels=1, cbar_kws={"label": "Pearson correlation", "shrink": 0.8}, ax=ax)
ax.set_title("49 industry portfolios · monthly return correlations, 1990–2025", pad=18)
ax.tick_params(axis="both", labelsize=8)
plt.xticks(rotation=90)
plt.yticks(rotation=0)
fig.tight_layout()
fig.savefig(RESULTS / "industry_correlation_1990_2025.png", dpi=160)
plt.show()
""")
md("""
## 7. Data quality findings and limitations

The output below is generated from the actual files. Sentinel counts match the retained missing
cells. The sample conversion table includes a sentinel example and observations across the history.
The largest returns deserve investigation before later modeling, even though they pass parsing
and unit checks. Keeping them avoids silently imposing an investment assumption during ingestion.
""")
code("""
findings = []
for name, summary in report["datasets"].items():
    findings.append(f"- **{name}**: {summary['rows']:,} rows × {summary['data_columns']} values; "
                    f"{summary['earliest_date']} to {summary['latest_date']}; {summary['missing_total']:,} missing cells; "
                    f"{summary['duplicate_dates']} duplicate dates; range {summary['minimum_return']:.2%} to "
                    f"{summary['maximum_return']:.2%}; {summary['flagged_observations']} review flags.")
findings.append(f"- Monthly industries and factors share {len(common_dates):,} dates.")
findings.append(f"- The 1990–2025 correlation sample has {len(correlation_sample)} months and "
                f"{int(correlation_sample.isna().sum().sum())} missing cells.")
display(Markdown("\\n".join(findings)))
""")
md("""
The source revises historical returns as its underlying data change. Since the January 2025
release, US research returns use CRSP CIZ, with monthly returns compounded from daily returns
and dividends reinvested on ex-dates. The risk-free source changes in June 2024. These provenance
facts matter for comparing vintages and future work; this task makes no adjustments for them.
See the [library notes](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
and [factor documentation](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html).

The source copyright notice is retained in the raw files. Public download access does not establish
an unrestricted redistribution license; no explicit dataset reuse license was identified in the reviewed
library pages. Consult the source before public redistribution. Raw archives and checksum records
provide an auditable local snapshot. Daily exchange-calendar completeness has not been independently
verified; source trading dates, including historical Saturdays, are preserved.

This completes Task 1. Feature engineering, labels, data splits, models, optimization and backtesting
are deferred to subsequent tasks.
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata["kernelspec"] = {"display_name": "Python (sector-rotation)", "language": "python", "name": "sector-rotation"}
nbf.write(notebook, root / "notebooks/01_data_exploration.ipynb")
print(f"Created {len(cells)} notebook cells")
