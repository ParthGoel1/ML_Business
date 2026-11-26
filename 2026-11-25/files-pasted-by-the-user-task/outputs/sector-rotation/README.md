# ML-Driven Industry Rotation: Opportunity Prediction and Risk-Aware Prospect Selection

Course project: Machine Learning–Driven Sector Rotation and Risk-Aware Portfolio Construction.
The objective is to select K = 5 of 49 US industries quarterly.
Task 1 covers environment setup, acquisition, inspection, cleaning, validation and descriptive exploration.
Task 2 adds fixed momentum and equal-weight financial baselines, portfolio accounting and backtesting.
Task 3 adds daily factors, the specified financial features, future targets and outcome-based partitions.
Task 4 trains and validates opportunity classifiers, freezes the selected models, and compares their top-five portfolios.
Task 5 forecasts industry volatility and freezes the validation-selected risk model.
Task 6 combines opportunity and risk rankings in strategies A–F, with lambda = 0.75 selected on validation data.
Task 7 adds robustness, attribution, cost-sensitivity and explainability diagnostics.
Task 8 consolidates the results, presentation, reproduction scripts and submission materials.
Two later exploratory diagnostics compare C–F with pure low-volatility selection, and LR with the broad market.
Kenneth French industry portfolios are **research portfolios, not directly tradable ETFs**.

## Project structure

```text
sector-rotation/
├── .venv/                           # local environment; recreate after moving the project
├── data/
│   ├── raw/                         # four original ZIPs, original CSVs, checksum manifest
│   └── processed/                   # four cleaned financial datasets and two learning panels
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_momentum_baseline.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_opportunity_modeling.ipynb
│   ├── 05_volatility_forecasting.ipynb
│   ├── 06_risk_aware_selection.ipynb
│   └── 07_robustness_and_explainability.ipynb
├── src/
│   ├── download_data.py             # Task 1
│   ├── preprocess_data.py
│   ├── baseline_strategies.py       # Task 2
│   ├── backtest.py
│   ├── evaluation.py
│   ├── feature_engineering.py       # Task 3
│   ├── target_engineering.py
│   ├── build_ml_dataset.py
│   ├── train_opportunity_models.py  # Task 4
│   ├── opportunity_backtest.py
│   ├── train_risk_models.py         # Task 5
│   ├── risk_reporting.py
│   ├── risk_aware_selection.py      # Task 6
│   ├── risk_aware_reporting.py
│   ├── robustness_analysis.py       # Task 7
│   ├── robustness_reporting.py
│   ├── consolidate_project.py       # Task 8
│   ├── build_final_presentation.py
│   ├── build_submission_manifest.py
│   ├── low_vol_diagnostic.py        # post-Task 8 exploratory diagnostics
│   ├── report_low_vol_diagnostic.py
│   └── market_benchmark_check.py
├── tests/
│   ├── test_preprocess_data.py
│   ├── test_backtest.py
│   ├── test_feature_engineering.py
│   ├── test_target_engineering.py
│   ├── test_opportunity_models.py
│   ├── test_risk_models.py
│   ├── test_risk_aware_selection.py
│   ├── test_robustness_analysis.py
│   ├── test_final_consolidation.py
│   ├── test_low_vol_diagnostic.py
│   └── test_market_benchmark.py
├── results/                         # Task 1 inspection, validation, flags, statistics and plots
│   ├── baseline/                    # Task 2 returns, weights, metrics, selections, logs and eight plots
│   ├── features/                    # Task 3 manifests, audits, summaries, logs and training-only charts
│   ├── opportunity/                 # Task 4 grids, frozen pipelines, predictions, metrics and nine plots
│   ├── risk/                        # Task 5 experiments, frozen pipelines, forecasts and eight plots
│   ├── risk_aware/                  # Task 6 scores, selections, portfolio results and six plots
│   ├── robustness/                  # Task 7 bootstrap, attribution, sensitivity and six plots
│   ├── final/                       # Task 8 reports, presentation, references and submission manifest
│   ├── diagnostic_low_volatility/   # exploratory diagnostic report, results and versioned deck
│   └── diagnostic_market_benchmark/ # exploratory LR-versus-market report and results
├── reproduce_project.py             # isolated frozen or full-rebuild reproduction
├── requirements.txt                 # required direct dependencies
├── requirements-lock.txt            # exact versions installed for this run
├── requirements-final.txt           # lock file plus presentation and PDF tooling
├── SUBMISSION_CHECKLIST.md
├── .gitignore
└── README.md
```

## Environment and reproduction

Run the following from the `sector-rotation` directory. Python 3.14.3 on macOS arm64 was used
for the delivered run. Python 3.12+ is a practical starting point on other systems, subject to
the package versions supported there. Keep an existing compatible `.venv` if one is already present.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/download_data.py
python src/preprocess_data.py
python -m unittest discover -s tests -v
python -m pip check
python -m ipykernel install --prefix .venv --name sector-rotation --display-name "Python (sector-rotation)"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=sector-rotation --ExecutePreprocessor.timeout=180 notebooks/01_data_exploration.ipynb
jupyter lab notebooks/01_data_exploration.ipynb
```

For the exact installed versions, replace the install command with
`python -m pip install -r requirements-lock.txt`. This lock is a snapshot from the tested platform;
wheel availability can differ by Python version and operating system. Virtual environments and
their kernel specifications contain local paths, so recreate them if moving the project.

Dependencies are pandas, numpy, matplotlib, seaborn, requests, jupyterlab, scikit-learn and xgboost.
`nbconvert` and `ipykernel` are explicitly included for reproducible notebook execution.
Scikit-learn and XGBoost are used in Task 4; Tasks 1–3 do not fit predictive models.

## Sources and acquisition

All files come from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

| Dataset | Original download |
|---|---|
| Monthly industry portfolios | [49_Industry_Portfolios_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip) |
| Daily industry portfolios | [49_Industry_Portfolios_daily_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip) |
| Monthly research factors | [F-F_Research_Data_Factors_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip) |
| Daily research factors (Task 3) | [F-F_Research_Data_Factors_daily_CSV.zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip) |

The downloader checks HTTP responses, uses bounded retries/timeouts, verifies ZIP integrity,
and retains archives plus CSV bytes unchanged. Existing archives are reused without network requests;
missing CSVs can be recovered from those archives. It refuses to overwrite a different existing raw CSV.
`data/raw/download_manifest.json` records URLs, sizes, SHA-256 checksums and first-recorded UTC times.
On failure it reports the dataset and reason and never creates substitute data.

For an intentional new vintage, preserve the entire old `data/raw/` directory elsewhere, create an
empty `data/raw/`, and rerun both scripts. Do not mix archives and CSVs from different vintages.
The delivered raw files identify the **202609 CRSP database**, acquired on 25 November 2026.

## Raw inspection and preprocessing

The executed notebook displays actual raw excerpts, detected headers, table boundaries, date formats,
all industry abbreviations and source metadata. `results/raw_inspection.json` provides the same
table inventory in machine-readable form.

The monthly industry source has eight tables: monthly and annual value/equal-weighted returns,
monthly firm counts and average firm size, plus two annual book-to-market summaries. The daily
source has value/equal-weighted returns. The factor source has monthly and annual tables.

Selection uses table titles, column headers and date-token lengths, not fixed row numbers.
Only value-weighted monthly/daily industry returns and monthly factors are processed.
Malformed rows, invalid dates, duplicate dates, unexpected columns and infinite numbers fail loudly.
Values in the source return tables are percentages. Documented sentinels `-99.99` and `-999` become
NaN **before dividing by 100**. No missing values are imputed and no unusual returns are clipped.

Monthly `YYYYMM` dates become calendar month-end `YYYY-MM-DD`; daily `YYYYMMDD` dates retain
their exact source dates. All observations are sorted chronologically. Month-end is a period label,
not a publication or information-availability timestamp. The full history remains in the CSVs.

## Processed datasets

Every CSV has a leading `date` column. The dimensions below exclude that column.
All data columns load as floating-point decimal returns. CSV missing values are blank fields,
which `pandas.read_csv` recognizes as NaN.

| File in `data/processed/` | Rows × data columns | Coverage |
|---|---:|---|
| `industry_returns_monthly.csv` | 1,203 × 49 | 1926-07-31 through 2026-09-30 |
| `industry_returns_daily.csv` | 26,338 × 49 | 1926-07-01 through 2026-09-30 |
| `market_factors_monthly.csv` | 1,203 × 5 | 1926-07-31 through 2026-09-30 |

Industry columns preserve the source abbreviations with whitespace stripped.
Factor columns are mapped as follows:

| Raw variable | Output column | Meaning |
|---|---|---|
| Mkt-RF | `market_excess_return` | Market return minus risk-free rate |
| SMB | `size_factor_return` | Small-minus-big return spread |
| HML | `value_factor_return` | High-minus-low book-to-market return spread |
| RF | `risk_free_rate` | One-month Treasury bill return |
| Derived | `market_return` | `market_excess_return + risk_free_rate` |

For July 1926, Agric is `0.0236`, market excess return is `0.0289`, the risk-free rate is `0.0022`,
and total market return is `0.0311`. On 1 July 1926, daily Agric is `0.0056`.

## Validation and findings

`results/validation_report.json` reports dimensions, date coverage, dtypes, missing values by column,
duplicates, extrema, sentinel counts, shared monthly dates and raw-to-clean sample comparisons.
The script compares **every selected raw cell** with its processed equivalent and checks CSV round trips.
The three `*_column_statistics.csv` reports contain per-column counts, missingness and return statistics.

- Both industry datasets have the same 49 columns. All three date indexes are unique and sorted.
- Monthly industry returns and factors share all 1,203 dates; neither monthly series has missing months.
- Monthly industries retain 2,868 missing cells. Daily industries retain 67,250. Factors have none.
  All observed sentinels in the selected tables are `-99.99`; support for `-999` is also implemented.
- Monthly industry returns range from −62.08% to +300%; daily returns range from −53.62% to +150%.
  There are no industry total returns below −100%, no infinities and no entirely missing rows.
- `results/suspicious_observations.csv` lists 66 monthly and 261 daily review flags. Thresholds are
  absolute returns above 50% monthly or 20% daily. These are investigation heuristics, not deletion
  criteria. For example, Paper's August 1932 return of +300% is retained exactly as supplied.
- There are 1,158 weekend daily rows. They are preserved as source observations; an independent
  historical exchange-calendar audit is outside this ingestion task.
- The heatmap uses 432 months from January 1990 through December 2025 with no missing industry cells.
  Its temporary sample does not restrict any saved historical dataset.

The notebook contains three charts: full-history market monthly returns, representative industry
monthly returns, and the 1990–2025 industry correlation heatmap. PNG copies are saved in `results/`.
It also reports the weighting distinction: value weighting gives larger firms more influence;
equal weighting gives smaller firms greater relative influence than value weighting.

## Limitations, provenance and usage

The library can revise historical observations. Its January 2025 release changed from CRSP FIZ
to CIZ; see the [library's methodology notice](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
The risk-free series changes source in June 2024; see the [factor documentation](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html).
Industry classifications and constituent availability vary historically; see the [industry construction details](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html).
Early missing industries mean full-history statistics use unequal observation counts.
The downloaded data are a revised historical snapshot, not point-in-time availability data.
Rounded source daily and monthly series need not compound to identical values.

The source carries copyright notices naming Eugene F. Fama and Kenneth R. French. No explicit
dataset reuse or redistribution license was identified in the reviewed library and methodology pages.
Public accessibility is not treated as a grant of unrestricted redistribution rights. Preserve attribution
and consult the source before public redistribution or commercial reuse. This project does not
relicense the data. `.gitignore` excludes local raw and processed data from version control by default.

Extreme returns are flagged but have not been independently adjudicated. Beyond those review items,
no data ingestion or notebook cell execution blockers remain. Task 1 did not include backtests.
Task 2 below adds financial baselines and reporting periods; neither task includes ML models,
supervised prediction labels, portfolio optimization, macroeconomic integration or dashboards.

## Task 2: fixed financial baselines

The default configuration uses 49 value-weighted industry portfolios, K=5, six-month compounded
momentum and quarterly rebalancing. At a December decision date, July–December returns determine
the next January–March holdings. Equal weights are assigned at quarter starts and drift thereafter.
The other baselines are equal weights across all 49 industries at quarterly starts and the supplied
total market return. The study preserves all 432 months from January 1990 through December 2025.
Earlier data supply lookbacks. Development (1990–2009), validation (2010–2014) and historical
evaluation (2015–2025) are reporting partitions; no parameters are optimized on evaluation results.

With the Task 1 environment active, run from the project root:

```bash
python src/backtest.py
python src/evaluation.py
python -m unittest discover -s tests -v > results/baseline/test_execution.log 2>&1
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=sector-rotation --ExecutePreprocessor.timeout=180 notebooks/02_momentum_baseline.ipynb
jupyter lab notebooks/02_momentum_baseline.ipynb
```

The delivered execution log includes 19 new baseline tests and seven existing preprocessing tests.
All passed. The executed notebook includes direct checks against the source CSVs. `evaluation.py`
uses a noninteractive Matplotlib backend, so it also renders figures without a graphical desktop.
In a restricted runtime, writable `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `IPYTHONDIR` and
`JUPYTER_RUNTIME_DIR` may be supplied as environment variables; these only relocate runtime caches.

Run `python src/backtest.py --help` for configurable start/end dates, K, lookback, illustrative
cost rates and output directory. For an intentionally different configuration, use a separate
`--output-dir` and pass the same directory to `evaluation.py`. The required delivered notebook
and independent reference checks describe the default configuration. Quarterly holding frequency
is explicit in `DEFAULT_CONFIG`; unsupported holding frequencies fail rather than silently changing
the accounting. Do not use the historical evaluation period to search for better parameters.

### Baseline outputs

All generated files are in `results/baseline/`:

| File | Contents |
|---|---|
| `config.json` | Fixed parameters, period boundaries and processed input SHA-256 checksums |
| `monthly_portfolio_returns.csv` | 432 rows per strategy, gross and 10/25-bps net returns, RF, market, decision and holding dates |
| `quarterly_portfolio_returns.csv` | 144 rows per strategy, consistent compounded quarterly returns |
| `quarterly_selections.csv` | Ranked top-K names, momentum scores, initial/end weights and realized quarterly outcomes |
| `portfolio_weights.csv` | Each holding's initial, beginning-month and ending-month weights plus realized monthly return |
| `turnover.csv` | Drift-based one-way turnover, gross risky notional, initial-formation indicator and assumed fee fractions |
| `strategy_performance.csv` | Monthly-primary and quarterly-comparison metrics for four periods and cost scenarios |
| `momentum_diagnostics.csv` | Precision@K, selected-name hit counts, turnover and consecutive-shortlist overlap |
| `industry_selection_frequency.csv` | Selection counts for every industry, including zero counts, in every period |
| `eligibility_exclusions.csv` | Lookback exclusions; empty for the delivered study |
| `excluded_holding_periods.csv` | Incomplete holding quarters; empty for the delivered study |
| `reference_comparison.csv` | Calculated versus supplied quarterly reference values and rounding differences |
| `accounting_validation.json` | Monthly/quarterly reconciliation and weight/reference checks |
| `run_validation.json` | Final input-preservation checks, test counts, notebook execution and visual-review evidence |
| `baseline_summary.md` | Financial findings, complete formulas, accounting conventions and limitations |
| `01_*.png` through `08_*.png` | Eight requested evaluation-period visualizations |
| `annual_returns_evaluation.csv` | Compounded calendar-year gross returns behind the annual-return plot |
| `test_execution.log`, `notebook_execution.log` | Test and notebook execution evidence |

Stored returns, weights, fractions and fee rates are decimals. CSV precision is 12 decimal places.
All input files under `data/raw/` and `data/processed/` are unchanged. Monthly industry data alone
drive selection and holdings; daily returns are not used for this baseline.
All 23 notebook code cells executed without cell errors and embedded all eight figures. The notebook
command exited successfully; the restricted runtime logged a process-enumeration permission warning
during kernel shutdown after execution. This did not affect the calculations or saved outputs.

### Accounting and costs

Momentum uses exactly six complete calendar months through the decision date. Ties break by
ascending industry identifier. Missing lookback observations exclude that industry, with a logged
reason. Too few eligible names causes failure. Future holding returns never determine selections.
Missing realized returns cause failure rather than hindsight substitution. Incomplete quarters are
explicitly excluded; internal calendar gaps cause failure to avoid a discontinuous wealth series.

Within a quarter, each industry's dollar holding compounds independently. Monthly portfolio
returns follow aggregate wealth, with no monthly rebalance. The compounded monthly portfolio
return is verified against the initial-weighted average of industry quarterly returns.

One-way turnover is half the sum of absolute changes between drifted and target weights, including
residual cash. Initial formation from cash is 100% turnover and is charged. Subsequent full replacement
also has 100% turnover. Gross risky traded notional counts buys and sells separately and generally
equals twice one-way turnover after formation. The quoted 10/25 bps apply **once to one-way turnover**.
For cost rate c and turnover T, the wealth haircut is cT; first-month net return is
`(1 - c*T) * (1 + gross_return) - 1`. This is a proportional target-weight approximation; it does not
solve for exact post-fee share trades. It is not an observed execution cost. The published market
benchmark is shown without modeled trading costs.

One continuous simulation starts in 1990. Reporting windows rebase wealth but preserve preceding
holdings and actual turnover at their starts. No new cash-entry fee is invented at a split boundary.

### Metrics and verified findings

For N observations and f=12 monthly or f=4 quarterly, CAGR is `product(1+r) ** (f/N) - 1`.
Volatility uses sample standard deviation times `sqrt(f)`. Sharpe uses the mean of `r-RF` divided
by its sample standard deviation, times `sqrt(f)`. Sortino uses the same mean divided by
`sqrt(mean(min(r-RF,0)**2))`, times `sqrt(f)`; the denominator includes every observation.
Quarterly RF compounds the three monthly RF observations. Drawdown includes initial wealth of 1.
Positive-quarter and market-outperformance percentages always use complete calendar quarters.
Undefined ratios are NaN. Full conventions are in `results/baseline/baseline_summary.md`.

For January 2015–December 2025, gross monthly-frequency results are:

| Strategy | CAGR | Annualized volatility | Sharpe | Final wealth from $100 |
|---|---:|---:|---:|---:|
| Top-5 momentum | 13.62% | 21.22% | 0.618 | $407.42 |
| Equal-weight 49 industries | 11.57% | 16.57% | 0.631 | $333.39 |
| Broad market | 13.32% | 15.54% | 0.764 | $395.52 |

All supplied quarterly references match within their rounding tolerances. Monthly and quarterly
volatility/Sharpe differ because their sampling frequencies differ. First-quarter 2015 selections
are Trans, Rtail, Clths, Guns and Hlth, with gross return 4.08733%.
Momentum beats the market in 47.73% of evaluation quarters; Precision@5 is 45.91%.
Its average one-way turnover is 67.36%. Assumed 10/25-bps costs reduce its CAGR to 13.32%/12.86%.
Its small gross return advantage over the market comes with higher volatility and a lower Sharpe.

### Interpretation limits

These are research portfolios, not directly tradable ETFs. The input history is a revised snapshot.
Month-end labels are not verified publication timestamps; next-quarter execution assumes the signal
can be acted upon then, without an established historical publication-lag adjustment. Transaction
costs are assumed, not observed. Taxes, implementation fees, impact and liquidity are not modeled.
Historical evaluation performance is not evidence of guaranteed future returns. No ML models,
supervised labels, ML feature engineering, volatility forecasting, regime detection, macroeconomic
integration or portfolio optimization are implemented. Task 2 stops at the baseline evaluation.

## Task 3: financial feature engineering and supervised datasets

Task 3 constructs inputs and outcomes for a future opportunity classifier and risk regressor. It does
not train models, fit preprocessing estimators, select features, change strategies or run ML backtests.
The existing monthly/daily industry datasets, monthly factors, baseline outputs and prior tests remain
unchanged. The acquisition manifest gains one daily-factor entry; its three prior entries are preserved.

### Reproduction

From the project root, with the existing virtual environment active:

```bash
python src/download_data.py
python src/preprocess_data.py --daily-factors-only
python src/build_ml_dataset.py
python -m unittest discover -s tests -v > results/features/test_execution.log 2>&1
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=sector-rotation --ExecutePreprocessor.timeout=180 notebooks/03_feature_engineering.ipynb
jupyter lab notebooks/03_feature_engineering.ipynb
```

For a fresh project, run `python src/preprocess_data.py` after downloading to process all four sources.
For an existing Task 1/2 project, `--daily-factors-only` leaves the original cleaned files and validation
reports untouched. The downloader reuses the three existing ZIPs without downloading them again.
No new package dependencies were required.

The daily-factor CSV contains 26,338 rows and five data columns, from 1926-07-01 through 2026-09-30.
Its raw header identifies the 202609 CRSP database. Dates align exactly with daily industry returns
both over full history and over the 9,067 reference dates in 1990–2025. All values are decimals,
there are no missing values or duplicate dates, and `market_return = market_excess_return + risk_free_rate`.
Raw structure, conversion comparisons, checksums and calendar alignment are recorded in
`results/features/daily_factor_validation.json`. The existing parser selects the daily table by its
header and date format, not fixed row offsets. No missing market return is forward-filled.

### Panels and feature contract

`data/processed/industry_ml_panel.csv` has **21,168 rows × 34 columns**, with one observation per
industry and month-end decision date. There are 49 industries and 432 dates from 1990-01-31 through
2025-12-31. `industry_ml_quarterly.csv` contains the **7,056 × 34** quarter-end subset, including
ineligible final-period observations with explicit flags. Earlier history supplies rolling windows.

Only **15 unique raw features** are model inputs: 14 numeric predictors plus categorical `industry`.
The industry identifier is also part of the panel key; it is not numerically or ordinally encoded.
The 34 output columns include identifiers, targets, date/split metadata, coverage counts and eligibility
flags. More panel columns do not imply more features. The exact model lists are:

```python
OPPORTUNITY_FEATURES = [
    "momentum_1m", "momentum_6m", "momentum_12_1", "volatility_63d",
    "volatility_ratio_21_252", "drawdown_252d", "beta_252d",
    "market_momentum_3m", "market_volatility_63d", "market_breadth_3m",
    "smb_3m", "hml_3m", "industry"
]
RISK_FEATURES = [
    "volatility_21d", "volatility_63d", "volatility_252d",
    "volatility_ratio_21_252", "drawdown_252d", "beta_252d",
    "market_volatility_63d", "industry"
]
```

`feature_manifest.json` also defines opportunity ablation groups A (momentum and identity), B
(industry risk), and C (market context), and future experiment lists A, A+B and A+B+C. No ablation
experiment is performed. It separately lists identifiers, targets, evaluation metadata and every
column prohibited as a model input. `feature_dictionary.csv` documents all 15 features' formulas,
financial meanings, source files, windows, units, model memberships and missing-value rules.

Key conventions:

- `momentum_6m` compounds t−5 through t. `momentum_12_1` compounds **11 monthly returns**,
  t−11 through t−1; a December 2019 decision uses January–November 2019.
- Historical volatilities use sample standard deviation (`ddof=1`) times sqrt(252), with exactly
  21, 63 or 252 complete daily observations. The 21/252 ratio is unitless; a zero denominator yields NaN.
- Drawdown uses the latest 252 observations and initial wealth 1, returning a nonpositive decimal.
- Beta uses 252 aligned daily pairs of industry-minus-RF and market-minus-RF returns, sample
  covariance divided by sample market variance. Missing pairs or zero/nonfinite variance yield NaN.
- Daily historical windows use the union of the source dates, keeping mismatches missing rather
  than dropping dates to extend a lookback. No imputation is performed.
- Market momentum compounds the latest three monthly total returns. Market volatility uses
  63 daily total market returns. Breadth counts strictly positive compounded three-month returns
  among industries with complete windows; eligible counts are audit metadata only.
- `smb_3m` and `hml_3m` sum three monthly factor spreads; they are not compounded portfolio returns.

### Targets and daily coverage

Future industry and total market returns compound the next three complete calendar months after
the decision month. `future_excess_return_3m` is industry return minus market return. Strictly greater
industry return gives `target_outperformance=1`; a tie gives 0; a missing outcome stays missing.

`target_volatility_3m` is the sample standard deviation of industry daily returns inside that future
calendar window times sqrt(252). Actual eligible windows contain **59–65 reference trading dates**,
not a fixed 63. The daily market-factor calendar must reach the endpoint or later, include all three
months and at least two dates. Industry returns must be valid on every reference date, with no extra
industry dates absent from the reference. Coverage counts and failure reasons are metadata. A date
missing from both source files cannot be independently detected without an external calendar audit.

`target_start_date` is strictly after `decision_date`. No target value uses an outcome after
2025-12-31, even though newer returns are available in the downloaded files. October–December 2025
features are retained, but all five future-outcome fields are missing and supervised eligibility is false.

### Outcome-based partitions and eligibility

All industries on one decision date have the same temporal `split`. A target must lie entirely within
its partition. `eligible_opportunity` additionally requires complete opportunity features and its class
label; `eligible_risk` requires complete risk features and its volatility target. `eligible_supervised`
is the intersection. `exclusion_reason` records why a row cannot be used. **Filter eligibility and split,
then select the explicit model feature list**; do not feed every panel column to an estimator.

| Split | Allowed target dates | Actual monthly decision dates | Eligible monthly rows | Eligible quarterly rows |
|---|---|---|---:|---:|
| `train` | 1990-01-01–2009-12-31 | 1990-01-31–2009-09-30 | 11,613 | 3,871 |
| `validation` | 2010-01-01–2014-12-31 | 2009-12-31–2014-09-30 | 2,842 | 980 |
| `historical_evaluation` | 2015-01-01–2025-12-31 | 2014-12-31–2025-09-30 | 6,370 | 2,156 |

Quarterly training decisions start in March 1990; the validation/evaluation first decisions are December
2009/2014. The requested panel starts in January 1990, so the earliest training target actually starts
in **February 1990**. No December 1989 decision row is created.

October and November 2009 and 2014 are `purged_boundary`: 196 monthly rows, zero quarterly rows.
October–December 2025 are `excluded_after_cutoff`: 147 monthly rows, including 49 quarterly rows.
Temporal purge rows remain auditable in the full panel but are never eligible training/evaluation rows.
There are no missing numeric historical features. The 147 missing classification targets and 147 missing
volatility targets arise entirely from the final cutoff. All other target windows are complete.

CSV loading example (no model fitting):

```python
import json
from pathlib import Path
import pandas as pd

manifest = json.loads(Path("results/features/feature_manifest.json").read_text())
panel = pd.read_csv(
    "data/processed/industry_ml_panel.csv",
    parse_dates=["decision_date", "target_start_date", "target_end_date"],
    dtype={"industry": "category", "target_outperformance": "Int64"},
)
train = panel.loc[panel["split"].eq("train") & panel["eligible_opportunity"]]
X = train[manifest["opportunity_features"]]
y = train[manifest["classification_target"]]
```

### Task 3 outputs and descriptive findings

`results/features/` contains the requested dictionary, manifest, split summary, validation report,
training-only correlation matrix, class balance, summary and charts. Supporting artifacts include:

- `daily_factor_validation.json` and daily-factor column statistics.
- `feature_window_audit.csv`, `missing_values.csv`, `high_correlation_pairs.csv`.
- `training_descriptive_statistics.csv`, `training_industry_outperformance.csv`.
- `worked_examples.json` with three independent actual-data calculations.
- `baseline_class_balance_comparison.json` reconciling Task 2 quarterly outcomes.
- `build_execution.log`, `test_execution.log`, `notebook_execution.log` and `run_validation.json`.

All eight discovery charts use **training data only**: feature distributions, correlations, class balance,
industry outperformance rates, future-volatility distribution, historical-versus-future volatility,
representative rolling betas and market breadth. Validation/evaluation inspection is restricted to
coverage, integrity and requested descriptive reporting.

Training correlations above 0.85 are volatility_21d versus volatility_63d (**0.8994**) and
volatility_63d versus volatility_252d (**0.8554**). All features are retained. Monthly class-1 rates are
50.2626% training, 51.7241% validation and 45.4474% historical evaluation. Training future-volatility
mean is 0.218575, median 0.182894 and 5th–95th percentiles 0.098158–0.459681, all annualized decimals.

Across the same 44 completed evaluation quarters used in Task 2, the universe outperformance rate
is **46.3358%**, compared with momentum Precision@5 of **45.9091%**. Industry and market returns
reconcile on the same decisions and target windows. Uniform random selection has this expected
unconditional hit rate, but random selection is not the primary investment benchmark. The comparison
is descriptive, not a significance claim or feature-tuning signal.

The three notebook examples are Banks at 1990-01-31, Oil at 2008-09-30 and Softw at 2019-12-31.
Their future windows contain 61, 64 and 62 trading dates, respectively. The notebook recomputes
momentum, risk, beta, context and targets from actual historical inputs.

### Verification and limits

All **58 tests pass**: the 26 existing tests plus 32 feature/target tests. Tests cover exact windows,
compounding, aligned excess-return beta, risk formulas, zero/invalid inputs, future-return/factor
perturbations, missing outcomes, strict tie rules, target coverage, split purging and the 2025 cutoff.
The 22 notebook code cells execute with no cell errors and embed eight charts. The runtime reports
a sandbox process-enumeration warning during kernel shutdown after successful execution; saved
outputs are complete. Original source/processed file checksums and baseline artifacts remain intact.

Adjacent monthly targets overlap, and contemporaneous industries share shocks. These rows are
not statistically independent. Future work must preserve temporal grouping and avoid random row
splits or fitting transformations on the entire panel. Task 3 fits no scaler, imputer, encoder, feature selector or
model. The 2015–2025 period is historical evaluation already inspected in Task 2.

Industry portfolios are research portfolios rather than directly tradable ETFs. The historical snapshot
is revised; month-end labels are assumed usable at decision dates, while actual historical publication
timestamps remain unverified. All supervised targets stop at December 2025. No additional features,
ML training, HAR/GARCH fitting, optimization, new strategy or ML backtest is included in Task 3.

## Task 4: opportunity prediction and frozen-model portfolio evaluation

The completed experiment is documented in [the results report](results/opportunity/opportunity_summary.md)
and [the executed notebook](notebooks/04_opportunity_modeling.ipynb). All calculations use the existing
downloaded financial datasets. Task 4 acquires no additional data and does not overwrite Task 1–3 data,
baseline results, feature artifacts or existing tests.

### Reproduce Task 4 from the project root

Use the delivered source/processed data and existing baseline/feature artifacts, or reproduce Tasks 1–3
first using their instructions above. Retaining the original data snapshot is necessary for exact results.
Use the locked environment for matching model behavior: scikit-learn 1.9.1, XGBoost 3.4.1, NumPy 2.5.5,
pandas 3.1.1, SciPy 1.18.1 and joblib 1.6.0. The pure-L2 setting uses the scikit-learn 1.9 `l1_ratio=0`
API; older sklearn releases need a compatible environment, not an unrecorded parameter substitution.

```bash
source .venv/bin/activate
python -m pip check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u src/train_opportunity_models.py --stage train > results/opportunity/training_execution.log 2>&1
python -u src/train_opportunity_models.py --stage evaluate > results/opportunity/evaluation_execution.log 2>&1
python -u src/opportunity_backtest.py > results/opportunity/backtest_execution.log 2>&1
python -m unittest discover -s tests -v > results/opportunity/test_execution.log 2>&1
python -m ipykernel install --prefix .venv --name sector-rotation --display-name "Python (sector-rotation)"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=sector-rotation --ExecutePreprocessor.timeout=180 notebooks/04_opportunity_modeling.ipynb > results/opportunity/notebook_execution.log 2>&1
```

The delivered run additionally redirected `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `IPYTHONDIR` and
`JUPYTER_RUNTIME_DIR` to writable workspace scratch directories. These are environment conveniences,
not modeling parameters. The notebook reads completed results and verifies predictions; it does not
rerun training. Repeating the train stage replaces Task 4 outputs with the same prescribed experiment;
the historical evaluation must not be used to change the experiment. Timestamps and serialized bytes
may differ across environments; configurations, source hashes and fit-data hashes are recorded.

Official implementation references: [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html),
[ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html),
and [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).

### Inputs, chronology and selection

The authoritative input contract is `results/features/feature_manifest.json`. Group A contains
`momentum_1m`, `momentum_6m`, `momentum_12_1`, `industry`. Group B adds `volatility_63d`,
`volatility_ratio_21_252`, `drawdown_252d`, `beta_252d`. Group C adds `market_momentum_3m`,
`market_volatility_63d`, `market_breadth_3m`, `smb_3m`, `hml_3m`. These are exactly 4/8/13 raw
features. Industry is an unordered category encoded inside each pipeline. No future outcomes, target,
date, split or audit field enters either classifier. Outcome metadata is joined after prediction.

| Use | Permitted outcome years | Eligible monthly rows | Eligible quarterly rows |
|---|---|---:|---:|
| Candidate fitting | 1990–2009 | 11,613 | 3,871 (not used for fitting) |
| Validation selection | 2010–2014 | 2,842 (used only in final refit) | 980 / 20 quarters |
| Frozen historical evaluation | 2015–2025 | 6,370 (not fitted) | 2,156 / 44 quarters |

Final fitting combines 14,455 monthly training and validation rows. All target windows must stay
inside their partition; all outcomes end by December 2025. Candidate fit decisions end September 2009;
final refit decisions end September 2014. Evaluation decisions span December 2014–September 2025,
and portfolio holding periods span January 2015–December 2025. Monthly targets overlap; neither
monthly rows nor contemporaneous industries constitute independent observations.

The 36 candidates are 12 Logistic Regression fits (four C values per group) and 24 XGBoost fits
(eight shallow-tree settings per group). `experiment_config.json` is written before fitting.
Selection maximizes mean quarterly Precision@5, with lower log loss as the tie-breaker; an exact
remaining tie resolves by candidate identifier. `selected_model_configs.json` is written before refit
and evaluation. Models and inputs are checksum-verified before the evaluation-only stage.

| Family | A: momentum | B: add risk | C: add context | Selected configuration |
|---|---:|---:|---:|---|
| Logistic Regression | 52% | **63%** | 58% | B, C=0.01, pure L2, lbfgs |
| XGBoost | 57% | **61%** | 60% | B, depth=3, trees=200, learning rate=0.03 |

These are validation Precision@5 values for the best prescribed candidate in each group. Logistic
Regression is the overall preferred configuration, selected before evaluation. LR uses numerical
StandardScaler and industry OneHotEncoder; XGBoost uses numerical passthrough and the same categorical
encoding. XGBoost fixed settings include min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
reg_lambda=5, binary:logistic, logloss, seed=42 and one CPU worker. No resampling, class weighting,
probability calibration, optimized threshold, extra predictor or retraining schedule is used.

### Historical results and interpretation

| Metric | Logistic Regression | XGBoost | Momentum |
|---|---:|---:|---:|
| Precision@5 | 48.18% | 47.73% | 45.91% |
| Pooled ROC-AUC | 0.4983 | 0.5010 | — |
| Mean within-quarter ROC-AUC | 0.5339 | 0.5236 | — |
| Mean within-quarter Spearman | 0.0587 | 0.0329 | — |
| Gross CAGR | 16.35% | 12.38% | 13.62% |
| CAGR at 10 bps | 16.08% | 12.10% | 13.31% |
| CAGR at 25 bps | 15.68% | 11.66% | 12.85% |
| Gross annualized volatility | 18.84% | 21.35% | 21.22% |
| Gross Sharpe | 0.799 | 0.565 | 0.618 |
| Gross maximum drawdown | −22.09% | −34.86% | −25.24% |
| Mean quarterly turnover, cash start | 57.81% | 64.34% | 67.82% |

The broad market has 13.32% CAGR, 15.54% volatility and 0.764 Sharpe. Equal-weight 49 industries
has 11.57% gross CAGR (11.54%/11.51% at 10/25 bps). Full monthly-primary and quarterly-secondary
metrics, class confusion counts and selection frequencies are saved in CSVs. Both ML models have
zero undefined quarterly AUC or Spearman dates. Classification uses the fixed 0.5 threshold.

The slightly higher shortlist hit rates represent five and four extra hits out of 220 selections.
Pooled discrimination remains near chance. Logistic Regression's better ranking coincides with
higher realized wealth, whereas XGBoost's does not; payoff magnitudes and timing matter. Neither
the small ranking differences nor the larger realized return differences establish significance.
Both ML strategies have lower turnover than momentum but remain concentrated and more volatile
than the market. XGBoost does not provide incremental benefit over LR in this experiment.

Adding historical risk improves best-per-group validation Precision@5; adding market context
does not. A shared context variable adds a common offset to fixed additive LR logits and therefore
cannot directly alter within-date rankings. Refitting may change other coefficients. XGBoost can
learn context interactions. The LR model's largest numerical coefficient is 12–1 momentum (+0.1244
per development SD); six-month momentum is negative conditional on the other inputs (−0.0810).
These are associations, not causal effects. XGBoost industry dummy gain sums to 79.46%; this
49-column aggregate is not directly comparable to a single numeric feature's opportunity to split.
Validation-only permutation effects are small and sometimes negative; none caused feature removal.

Both models show aggregate overconfidence in evaluation: predicted-class confidence exceeds
accuracy by 3.31/3.74 percentage points, and ten-bin ECE is 0.0422/0.0450. Mean probabilities
(0.5055/0.5084) exceed the observed outperformance fraction (0.4634). Bin counts, reliability curves
and Brier/log-loss metrics are reported; sparse bins and dependence limit calibration conclusions.

### Accounting, examples and delivered files

`backtest.run_backtest` has one optional `additional_allocations` argument. Existing defaults and
accounting remain intact. All four active portfolios start from cash in January 2015, select and
rebalance quarterly, then allow monthly weight drift. Fees follow Task 2: one-way turnover is half
the absolute change in risky plus cash weights; fee=c×turnover, deducted before the first month's
gross return. Initial turnover is 1. The market is an uncharged benchmark. Gross baseline returns
match the original continuous-history results; only the January 2015 fee changes. The saved
reconciliation verifies terminal-wealth ratio `(1−c)/(1−c×original_first_turnover)` and unchanged
later monthly net returns. Prior baseline files are untouched.

Three example holding quarters were fixed before evaluation:

| Holding quarter | LR five selected industries | LR gross return | XGB gross return | Market return |
|---|---|---:|---:|---:|
| 2015 Q1 | Ships, Trans, Guns, Hlth, LabEq | 6.08% | 1.23% | 1.70% |
| 2020 Q1 | LabEq, Guns, ElcEq, Chips, Toys | −21.82% | −30.60% | −20.20% |
| 2025 Q4 | Smoke, Banks, Fin, Aero, Guns | 1.07% | −0.33% | 2.48% |

The notebook and `worked_prediction_examples.csv` contain both models' five holdings, probabilities,
historical features, actual industry outcomes, and gross/net portfolio comparisons for each example.

New code: `src/train_opportunity_models.py`, `src/opportunity_backtest.py`,
`tests/test_opportunity_models.py`, `notebooks/04_opportunity_modeling.ipynb`.
Modified existing files: `src/backtest.py` (optional allocation input) and this README.

`results/opportunity/` contains all requested outputs plus:

- Four serialized pipelines: two training-only candidates and two final frozen models.
- `model_provenance.json`, `evaluation_audit.json`, `portfolio_validation.json`, `run_validation.json`.
- Validation and evaluation predictions, per-quarter metrics, best-per-group ablation results.
- Monthly/quarterly portfolio returns, holdings/weights, turnover and industry selection counts.
- Calibration bins/summary, baseline reconciliation and three worked examples.
- Nine PNG charts and execution logs for training, evaluation, backtesting, tests and notebook.

All **78 tests pass** (58 existing plus 20 new synthetic tests). The notebook executes all 19 code
cells without cell errors and embeds nine charts. A sandbox process-enumeration warning occurs
during kernel shutdown after successful execution; notebook outputs are saved and nbconvert exits
successfully. Preservation hashes verify the earlier data, tests, baseline and feature results.

Only 20 validation quarters support 36 candidates, with overlapping and correlated outcomes.
The historical evaluation period has already been inspected for baselines. French portfolios are
revised research series with unverified publication-time availability and are not executable ETFs.
Labels through December 2014 are assumed available for January 2015 deployment. Costs are
illustrative; capacity, taxes and execution timing are unmodeled. These remain research limitations.
Task 4 stops here: no volatility forecasting, macro integration, optimizer or subsequent phase is added.

## Task 5: industry volatility forecasting

Task 5 is implemented in `src/train_risk_models.py`, with reproducible reporting in
`src/risk_reporting.py`, synthetic tests in `tests/test_risk_models.py`, and the executed
`notebooks/05_volatility_forecasting.ipynb`. Results, pipelines and eight charts are in
`results/risk/`; see `risk_summary.md` for all experiments, diagnostics and worked examples.
Existing data, code, tests, opportunity pipelines and earlier results remain unchanged.
Logistic Regression remains the frozen primary opportunity model.

Run from the project root in the existing locked environment:

```bash
source .venv/bin/activate
mkdir -p results/risk
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u src/train_risk_models.py --stage train > results/risk/training_execution.log 2>&1
python -u src/train_risk_models.py --stage evaluate > results/risk/evaluation_execution.log 2>&1
python src/risk_reporting.py > results/risk/reporting_execution.log 2>&1
python -m unittest discover -s tests -v > results/risk/test_execution.log 2>&1
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=sector-rotation --ExecutePreprocessor.timeout=180 notebooks/05_volatility_forecasting.ipynb > results/risk/notebook_execution.log 2>&1
```

Reporting regenerates the unexecuted notebook; execute it afterward. Writable runtime-cache
locations may be supplied through MPLCONFIGDIR, IPYTHONDIR and JUPYTER_RUNTIME_DIR.
Jupyter requires permission to create a local kernel socket.

The risk manifest supplies exactly eight available inputs. HAR and XGBoost A use only
21/63/252-day volatility; XGBoost B uses all eight, encoding industry as unordered categorical
indicators. No new predictor is engineered. HAR logs its three predictors; Ridge scales them
inside a development-fitted pipeline. XGBoost uses numerical inputs in original scales.
Both fitted families predict log future volatility and exponentiate without a bias correction.
This does not necessarily estimate conditional arithmetic mean volatility. Nonpositive or
nonfinite values raise errors, without silent imputation or clipping. HAR is an adaptation,
not an exact original HAR-RV replication.

All candidates use 11,613 eligible monthly training rows with outcomes in 1990–2009.
Selection uses 980 quarterly validation rows with outcomes in 2010–2014. Final fits use
14,455 monthly train-plus-validation rows and remain fixed for 2,156 evaluation rows over
44 quarters in 2015–2025. Boundary-crossing windows are excluded by the existing partitions;
no 2026 outcomes enter. Outcomes are attached only after forecasting. The search space is
saved before fitting; selection is saved before frozen historical evaluation.

Twenty fitted candidates (OLS, Ridge alpha 0.1/1/10, and sixteen prescribed XGBoost settings)
plus two persistence baselines are compared by original-scale validation MAE, then RMSE.
Best HAR is Ridge alpha=10. The preferred approach is XGBoost A, depth=2, 100 trees,
learning_rate=0.03, min_child_weight=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=5,
objective=reg:squarederror, seed=42. CPU histogram training uses one worker. Full parameters,
package versions, feature order, source checksums and fit-data hashes are recorded.

| Approach | Validation MAE (pp) | Historical MAE (pp) | Historical RMSE (pp) | Historical quarterly Spearman |
|---|---:|---:|---:|---:|
| Recent persistence | 5.986 | 6.788 | 11.013 | 0.7982 |
| Long-term persistence | 6.694 | 7.199 | 10.973 | 0.8203 |
| HAR Ridge 10 | 5.208 | 5.796 | 9.916 | 0.8240 |
| XGBoost A | 5.081 | 5.862 | 9.925 | 0.8244 |

Here pp means annualized-volatility percentage points: MAE 0.05 equals five pp.
HAR slightly beats XGBoost historically, but the preferred approach remains the validation
winner. Extra risk features do not improve validation MAE. Long-term persistence has lower
historical QLIKE than either fitted model, so improvements depend on the loss function.
Strong risk-ranking correlations contrast with weak relative-outperformance prediction in
Task 4; regression and classification metrics are not directly comparable.

The preferred model's predicted least/most volatile groups realize average annualized volatility
of 15.60%/38.16%. Overlap with actual bottom/top five averages 2.55/3.68 industries.
Every model underestimates all 49 industries in COVID 2020 Q1; XGBoost bias is −47.77 pp.
Its 2022 bias is −5.17 pp; remaining-quarter bias is +0.07 pp. Realized-volatility quintiles
are evaluation-only descriptive diagnostics. These results do not support treating forecasts
as protection from unexpected shocks.

`preferred_risk_forecasts.csv` supplies 2,156 unique decision_date/industry keys, model identifier,
forecast and risk rank, without future outcome columns. Keys match the frozen LR opportunity
predictions. `evaluation_predictions.csv` contains all 8,624 forecasts with outcomes and errors;
`quarterly_risk_rankings.csv` contains 176 quarterly diagnostics. No investment policy or
portfolio backtest is constructed. Three predeclared examples are Banks at December 2014,
Oil at December 2019 and Softw at December 2021; all inputs and forecasts are saved in
`worked_examples.csv` and explained in the notebook.

All 88 tests pass: 78 existing plus 10 new synthetic risk tests. They check manifest and forbidden
columns, temporal boundaries and evaluation-fit rejection, persistence, positive/log transforms,
known MAE/RMSE/QLIKE, deterministic complete rankings, future-target perturbation, pipeline
reloads and training-fitted scaling. `run_validation.json` records notebook execution and
preservation hashes. No prior artifacts are overwritten.

Only 20 validation quarters support selection; overlapping monthly targets and cross-industry
shocks reduce effective independence. Historical evaluation was already inspected in earlier
tasks and is not an untouched holdout. Revised research portfolios and unverified historical
publication timestamps remain limitations. Exponentiation, stress underprediction and metric
choice matter. No causal, significance, live-performance or forecast-interval claim is made.
Task 5 stops without opportunity retraining, extra features, macro data, GARCH, covariance
forecasting, walk-forward retraining, portfolio optimization or risk-aware investment strategies.

## Task 6: risk-aware industry prospect selection

Task 6 combines the frozen LR opportunity and validation-selected XGBoost risk forecasts.
Implementation: `src/risk_aware_selection.py`; reporting: `src/risk_aware_reporting.py`;
tests: `tests/test_risk_aware_selection.py`; executed notebook:
`notebooks/06_risk_aware_selection.ipynb`. All new results are in `results/risk_aware/`.
See `risk_aware_summary.md` for full metrics and all three worked shortlist decisions.

Reproduce from the project root in the existing locked environment:

```bash
source .venv/bin/activate
mkdir -p results/risk_aware
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u src/risk_aware_selection.py --stage validate > results/risk_aware/validation_execution.log 2>&1
python -u src/risk_aware_selection.py --stage evaluate > results/risk_aware/evaluation_execution.log 2>&1
python -m unittest discover -s tests -v > results/risk_aware/test_execution.log 2>&1
python src/risk_aware_reporting.py > results/risk_aware/reporting_execution.log 2>&1
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=sector-rotation --ExecutePreprocessor.timeout=180 notebooks/06_risk_aware_selection.ipynb > results/risk_aware/notebook_execution.log 2>&1
```

Reporting regenerates the unexecuted notebook; execute afterward. Runtime-cache directories may
be redirected as in earlier tasks, and Jupyter requires a local kernel socket. No new data is acquired.
Existing training-only LR is loaded. The already-selected XGBoost configuration is reconstructed on
training-only observations to verify saved validation forecasts; there is no hyperparameter search or
final-model retraining. Prediction provenance, input hashes and selection timestamps are saved.

Validation merges 980 observations over 20 quarters; historical evaluation merges 2,156 over
44 quarters, each with 49 unique industries. All joins enforce identical one-to-one keys. Probabilities
are finite in [0,1], and historical/predicted volatility is positive and finite. `merged_predictions.csv`
and `quarterly_scores.csv` contain decision inputs and scores without future outcomes. Outcomes
are attached to selections and worked examples only after decisions are computed.

Strategies A/B are momentum/LR probability. C/D combine those respective signals with historical
63-day volatility; E/F combine them with forecast volatility. All use five equal initial weights of 20%,
quarterly rebalancing and monthly weight drift through the existing backtest engine. Equal-weight 49
and the broad market remain benchmarks. All active strategies start from cash in both comparisons.
A and B reproduce Task 4 common-cash-start monthly gross and net returns within numerical tolerance.

Scores use average cross-sectional ranks for ties and normalization (rank−1)/(N−1). Opportunity ranks
ascend; risk ranks descend. Score=(1−lambda)×opportunity percentile+lambda×risk attractiveness.
Final score ties sort by industry identifier. This is a multi-criteria heuristic, not expected return,
Sharpe forecasting, covariance modeling or capital optimization.

The shared lambda is **0.75**, selected by mean validation net monthly Sharpe across C–F at 25 bps.
Candidate means were 1.0312/1.0662/1.3668/1.6494 for lambda 0.10/0.25/0.50/0.75. Lambda zero
(reference only) scored 0.9813. Exact selection ties prefer the smaller lambda. The weight was recorded
before this task's historical evaluation; no historical sensitivity search or strategy redesign was done.

| Strategy | Gross CAGR | CAGR 10 bps | CAGR 25 bps | Portfolio volatility | Gross Sharpe | Average turnover |
|---|---:|---:|---:|---:|---:|---:|
| A Momentum | 13.62% | 13.31% | 12.85% | 21.22% | 0.618 | 67.82% |
| B LR probability | 16.35% | 16.08% | 15.68% | 18.84% | 0.799 | 57.81% |
| C Momentum + historical risk | 9.07% | 8.82% | 8.43% | 13.45% | 0.572 | 59.45% |
| D LR + historical risk | 10.69% | 10.43% | 10.04% | 13.80% | 0.668 | 59.56% |
| E Momentum + forecast risk | 8.29% | 8.09% | 7.78% | 12.74% | 0.539 | 47.78% |
| F LR + forecast risk | 10.20% | 9.99% | 9.68% | 12.86% | 0.671 | 47.44% |

All risk-aware strategies reduce historical volatility but sacrifice CAGR versus their opportunity-only
counterparts. E versus C lowers volatility by 0.72 pp and turnover by 11.68 pp, but lowers CAGR by
0.78 pp and Sharpe by 0.032. F versus D lowers volatility by 0.94 pp and turnover by 12.12 pp,
but lowers CAGR by 0.49 pp; its Sharpe is only 0.003 higher. F's Sharpe remains below B's.
Forecast risk therefore has mixed incremental decision value. No final strategy is selected solely
because it wins a historical metric. The validation-selected procedure is distinguished from these
retrospective comparisons; no significance claims are made.

COVID 2020 Q1 gross returns were A −23.45%, B −21.82%, C −14.22%, D −20.20%, E −19.04%,
F −17.87%, versus market −20.20%. In 2022, F returned +3.27%, D +3.14%, B +16.42% and market
−19.92%. Stress protection is neither uniform nor guaranteed by lower individual-industry volatility.
Portfolio volatility above is measured from monthly portfolio returns; selected-industry average
volatility is reported separately. Quarterly excess return is versus market, with RF-relative excess
also saved. Benchmark Precision@5 and five-name overlap are undefined and remain blank.

`worked_shortlist_examples.csv` contains all 882 candidate-strategy rows for decisions December 2014,
December 2019 and December 2021. It includes inputs, percentiles, scores, selection status, entry/exit
versus A/B, score cutoff explanations and subsequent outcomes. For example, Rtail enters F in December
2014 with opportunity percentile 0.4375, risk attractiveness 0.9583 and score 0.8281. It replaces a name
with a lower combined score, not because of any subsequent realized outcome. The high lambda often
replaces the entire opportunity-only shortlist with relatively stable industries.

All 98 tests pass (88 existing plus 10 new scoring/alignment tests). They cover one-to-one alignment,
invalid inputs, complete universes, normalized tied ranks, risk direction, weighted scores, five-name
selection, deterministic ties, lambda-zero equivalence, future-outcome invariance and lambda choice.
Execution checks additionally verify training-only prediction provenance, selection chronology,
portfolio accounting, transaction costs and Task 4 reconciliation. Preservation hashes and notebook
execution details are in `run_validation.json`. All previous datasets, models, code and results remain
unchanged; only this README is modified among existing project files.

Only 20 validation quarters support an additional selection layer. Monthly targets overlap, industries
share shocks, and 2015–2025 has been inspected in earlier tasks. A high lambda prioritizes relative low
risk; ranks discard absolute magnitudes and covariance. Research portfolios are revised, publication
availability is unverified, and costs remain illustrative. No advanced optimization, macro variables,
new predictor, walk-forward retraining or historical-driven parameter selection was introduced.
Task 6 stops here.

## Task 7: robustness, attribution and decision explainability

Task 7 is diagnostic. Frozen LR, frozen XGBoost risk, lambda=0.75 and all prior experiments remain
unchanged. New source files are `src/robustness_analysis.py` and `src/robustness_reporting.py`,
with `tests/test_robustness_analysis.py` and `notebooks/07_robustness_and_explainability.ipynb`.
All outputs are under `results/robustness/`; see `robustness_summary.md` for the integrated report.

Reproduce from the project root in the existing locked environment:

```bash
source .venv/bin/activate
mkdir -p results/robustness
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=../../work/mpl python -u src/robustness_analysis.py > results/robustness/analysis_execution.log 2>&1
python -m unittest discover -s tests -v > results/robustness/test_execution.log 2>&1
MPLCONFIGDIR=../../work/mpl python src/robustness_reporting.py > results/robustness/reporting_execution.log 2>&1
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=sector-rotation --ExecutePreprocessor.timeout=180 notebooks/07_robustness_and_explainability.ipynb > results/robustness/notebook_execution.log 2>&1
```

Reporting regenerates the unexecuted notebook; execute it afterward. Jupyter needs a local kernel
socket; runtime cache directories may be redirected as in previous tasks.

Two fixed exploratory benchmarks use existing features: top-five 12–1 momentum, and six-month
momentum divided by historical 63-day annualized volatility. Nonpositive/invalid denominators fail
explicitly. These rules were proposed after historical inspection; they are not independently
predeclared confirmatory experiments. The existing portfolio engine, quarterly 20% allocations,
weight drift, common January 2015 cash start and one-way-turnover costs are reused.

| Approach | Gross CAGR | Net CAGR at 25 bps | Gross volatility | Gross Sharpe |
|---|---:|---:|---:|---:|
| Six-month momentum (A) | 13.62% | 12.85% | 21.22% | 0.618 |
| LR opportunity (B) | 16.35% | 15.68% | 18.84% | 0.799 |
| 12–1 momentum | 14.17% | 13.62% | 21.39% | 0.639 |
| Risk-adjusted momentum | 10.27% | 9.48% | 19.97% | 0.495 |

Paired B−A, F−B, F−D and E−C results include gross/25-bps quarterly differences, medians, positive
fractions, extremes, CAGR/volatility/Sharpe/turnover differences and full quarter distributions.
B exceeds A in 65.91% of gross quarters; its mean difference is +0.460 pp and median +0.886 pp.
The strongest B−A outcome quarter is 2022 Q1 (+18.01 pp); the weakest is 2020 Q4 (−22.34 pp).
Dates in comparison CSVs identify the preceding decision date.

Bootstrap uses seed 42, 10,000 paired replications, primary four-quarter moving blocks and sensitivity
to two/eight-quarter blocks. Overlapping noncircular blocks are sampled uniformly by valid start,
concatenated and trimmed to 44 quarters. Each sampled quarter retains its three monthly observations;
the same indices align strategies, market, RF and complete-quarter hit counts. Monthly metrics are
recomputed on every sample. Realized costs are resampled without hypothetical rebalancing at block
joins. The intervals are conditional on fitted strategies and this historical sample, excluding much
selection uncertainty, revisions and future regime change. Boundary-quarter sampling weights differ
from interior weights. Only 44 quarters and multiple comparisons limit inference.

For B−A gross CAGR, the estimated difference is +2.73 pp with primary 95% interval −7.67 to +11.12 pp.
The Sharpe difference is +0.181 with interval −0.133 to +0.528. Precision@5 difference is +2.27 pp
with interval −7.27 to +11.36 pp. F−D volatility difference is −0.94 pp with a primary interval below
zero, while its CAGR and Sharpe intervals span zero. These do not establish comprehensive statistical
significance or reliably superior investment performance.

Subperiods preserve existing turnover/costs and rebase wealth for descriptive metrics; they do not
restart portfolios from cash. LR leads momentum in 2015–2019 (11.12% versus 7.15% CAGR) and
2022–2025 (18.75% versus 8.15%), but trails in 2020–2021 (25.32% versus 45.22%). Its advantage is
not uniform. Calendar-year returns and all quarterly returns are supplied. Short subperiods are unstable.

Industry contribution equals 20% times its compounded quarter return and reconciles to gross portfolio
return. Guns, Chips, Clths, MedEq and Steel lead positive B−A arithmetic contributions; Autos, Gold,
Fun, LabEq and Cnstr lead negative contributions. Selection frequencies and selected/rejected outcome
statistics are saved. Summing quarterly contributions is arithmetic attribution, not attribution of
compounded terminal wealth. Outperformance is market-relative and need not be an absolute gain.
Observed contributions are not causal effects.

The December 2014, December 2019 and December 2021 examples compare A/B/F shortlists, overlap,
entrants/leavers and subsequent outcomes. `shortlist_explanations.csv` contains only decision inputs;
`shortlist_outcomes.csv` separates future evaluation evidence. LR terms equal transformed features
multiplied by frozen coefficients, plus intercept. All 147 example industry-date logits reconcile within
1e−12; ranks 4–7 highlight selected/rejected industries around the cutoff. Full encoded terms and
intercepts are saved; the plot shows numerical terms only. These explain fitted scores, not causation.

Cost sensitivity covers 0/10/25/50/100 bps for all strategies and exploratory benchmarks. At 100 bps,
CAGR is A 10.57%, B 13.68%, F 8.12%; Sharpe is 0.490/0.676/0.523. Existing 0/10/25-bps returns
reconcile. No cost result changes the selected procedure.

All 105 tests pass (98 existing plus seven new diagnostic tests): seeded reproducibility, consecutive
paired blocks, monthly preservation, identical-strategy zero differences, attribution, deterministic
baseline ranks, invalid denominator handling, outcome independence and logit decomposition.
Execution checks additionally verify existing returns, model hashes, accounting and preserved files.
`run_validation.json` records notebook execution and preservation checks. Only README is modified
among existing project files.

Across Tasks 1–7, the evidence supports sound data/accounting and informative relative-risk forecasts,
but weak outperformance classification, uncertain return advantages and stress underprediction remain.
Simple alternative rules can achieve some improvement; practical forecast-risk value is primarily lower
risk/turnover here, with sacrificed return. No new models, predictors, macro data, optimizer or
historical-driven tuning were added. Task 7 stops here.

## Task 8 — final consolidation and submission

The final research report is `results/final/project_summary.md`; the concise overview is `results/final/project_one_pager.md`. The editable presentation and matching PDF are in `results/final/presentation/`, with 11 main slides (12 minutes), a technical appendix, actual PowerPoint speaker notes and 61 prepared Q&A answers. Charts use preserved historical observations; no new model or strategy was selected during consolidation.

Use Python **3.14.3**, the version used for the verified runs. From the project root:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-final.txt
.venv/bin/python -m pip check
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
.venv/bin/python src/consolidate_project.py
.venv/bin/python src/build_final_presentation.py
.venv/bin/python -m unittest discover -s tests -v
```

`requirements-final.txt` extends the original pinned environment with presentation and PDF tooling. PowerPoint generation uses python-pptx; PDF conversion additionally requires LibreOffice's `soffice` on PATH. A missing converter leaves an explicit export-required notice; it does not pretend to produce a PDF. The verified environment had a working converter. PowerPoint text, tables and shapes remain editable; financial charts are embedded, source-linked images with PNG/SVG assets.

Safe isolated reproduction (uses the preserved local data by default):

```bash
.venv/bin/python reproduce_project.py --use-local-data --frozen-experiment --run-tests --build-presentation
.venv/bin/python reproduce_project.py --use-local-data --full-rebuild --run-tests
```

The default mode reevaluates already-frozen models; it does not fit models, rerun selection or overwrite the research project. Full rebuild reruns preprocessing, features and only the original prescribed training/validation experiments in a new directory. Both compare predictions, portfolio results, bootstrap outputs and final strategy tables against the preserved project, using numerical tolerances `rtol=1e-8`, `atol=1e-10`. Each run writes command logs, test logs and a verification receipt. The default destination is a new timestamped directory outside the project; `--output-dir` accepts only a new isolated path. Existing destinations and destinations inside the project are rejected.

The original preserved `data/` and prior frozen `results/` are required for exact-vintage reproduction. Financial source files are not automatically licensed for redistribution. See `results/final/data_sources.md` for URLs, dates and checksum manifests, and `SUBMISSION_CHECKLIST.md` for the approved-university-process action. Downloading today's files does not reconstruct an old vintage. Explicit updated-vintage research, which may change all results, is separately opt-in:

```bash
.venv/bin/python reproduce_project.py --full-rebuild --updated-data --run-tests
```

The updated-vintage command is documented but was not run in Task 8. It is not an exact historical reproduction claim. It retains the original experiment's fixed date rules and validation checks; upstream changes can require investigation rather than silently passing.

`results/final/submission_manifest.csv` identifies the academic deliverables, source code and conditional data files without distributing a redundant copy of the research archive. It excludes environments, caches, temporary files and unrelated artifacts. `results/final/task8_validation.json` and `results/final/implementation_report.md` record the actual checks and changed-file inventory. The project has **not** been submitted. Team names, final rehearsal, instructor formatting/upload requirements and data-redistribution authorization remain human actions.

## Exploratory low-volatility diagnostic (added after Task 8)

This diagnostic asks how far the risk-aware strategies C–F differ from simply holding low-volatility
industries. It adds two benchmarks at lambda=1: the five industries with the lowest historical 63-day
volatility, and the five with the lowest frozen XGBoost forecast volatility. Opportunity signals have zero
weight. Code: `src/low_vol_diagnostic.py`, `src/report_low_vol_diagnostic.py` and
`tests/test_low_vol_diagnostic.py`. Outputs: `results/diagnostic_low_volatility/`; start with
[the diagnostic report](results/diagnostic_low_volatility/diagnostic_report.md).

Both benchmarks were proposed **after** inspecting 2015–2025 results. They are exploratory: they do not
replace the validation-selected lambda=0.75, change a frozen model or establish a preferred strategy.

| Strategy | Gross CAGR | CAGR 25 bps | Portfolio volatility | Gross Sharpe | Average turnover |
|---|---:|---:|---:|---:|---:|
| Historical risk only | 8.52% | 7.97% | 13.29% | 0.539 | 51.12% |
| Forecast risk only | 7.62% | 7.14% | 13.03% | 0.482 | 43.87% |
| C Momentum + historical risk | 9.07% | 8.43% | 13.45% | 0.572 | 59.45% |
| D LR + historical risk | 10.69% | 10.04% | 13.80% | 0.668 | 59.56% |
| E Momentum + forecast risk | 8.29% | 7.78% | 12.74% | 0.539 | 47.78% |
| F LR + forecast risk | 10.20% | 9.68% | 12.86% | 0.671 | 47.44% |

Adding an opportunity signal raised realized CAGR and Sharpe over the matching risk-only benchmark, most
for LR (D and F), but not every metric improved. Forecast-only selection had lower volatility and turnover
than historical-only, with lower CAGR and Sharpe. F shares an average 3.32 of five holdings with
forecast-only and 2.77 with historical-only, so low-volatility preference explains much of its shortlist.
With 44 dependent quarters, these differences do not establish reliable incremental skill.

Reproduce from the project root:

```bash
.venv/bin/python src/low_vol_diagnostic.py
.venv/bin/python src/report_low_vol_diagnostic.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/build_submission_manifest.py
```

The report script overwrites `diagnostic_report.md`, dropping its separately added "Verification" section,
and requires LibreOffice's `soffice` on PATH for the PDF. `reproduce_project.py` copies these outputs but does
not rebuild or compare them. The versioned 52-slide presentation and PDF in this folder keep the original
11 main slides; the Task 8 presentation is unchanged.

`test_execution.log` records 118 tests passing (112 existing plus six new). `preservation_check.json` records
339 earlier files unchanged when the diagnostic was completed. This README section, the README's
title, introduction and project tree, and the diagnostic entries in `src/build_submission_manifest.py` and
`results/final/submission_manifest.csv` were added or updated later.

## Exploratory LR-versus-market check (added after Task 8)

Task 7's paired bootstrap compares LR (strategy B) with momentum, not with the broad market. This check adds
that comparison using the frozen Task 6 returns and Task 7's method: seed 42, 10,000 paired draws and 4/2/8-quarter
blocks. Code: `src/market_benchmark_check.py` and `tests/test_market_benchmark.py`. Outputs:
`results/diagnostic_market_benchmark/`; start with
[the diagnostic report](results/diagnostic_market_benchmark/diagnostic_report.md).

It was proposed **after** inspecting 2015–2025 results, including LR's strong 2022. It is exploratory, changes no
model, strategy or parameter, and supplies no new selection evidence.

| LR minus market, four-quarter blocks | Gross estimate | Gross 95% interval | 25-bps estimate | 25-bps 95% interval |
|---|---:|---:|---:|---:|
| CAGR | +3.04 pp | −5.18 to +12.49 pp | +2.37 pp | −5.85 to +11.83 pp |
| Sharpe | +0.035 | −0.453 to +0.500 | +0.005 | −0.486 to +0.471 |
| Annualized alpha | +3.53 pp | −4.49 to +12.51 pp | +2.96 pp | −5.06 to +11.97 pp |
| Volatility | +3.30 pp | +2.11 to +4.56 pp | +3.29 pp | +2.10 to +4.53 pp |

Every return-advantage interval includes zero, including the two- and eight-quarter sensitivities for CAGR, Sharpe
and alpha. LR's higher volatility is the only difference here whose interval excludes zero. LR beat the market in 22
of 44 quarters and 7 of 11 calendar years. Excluding each year in turn, LR's gross CAGR falls below the market's only
without 2022 (16.35% versus 17.32%); without any other single year it stays 1.8–5.3 pp ahead. Excluding years is
descriptive and joins non-adjacent months. These results do not establish that LR beats the market, and intervals
that include zero do not prove that it has no edge.

Reproduce from the project root:

```bash
.venv/bin/python src/market_benchmark_check.py
.venv/bin/python -m unittest discover -s tests -p "test_market_benchmark.py" -v
.venv/bin/python src/build_submission_manifest.py
```

The six new tests pass; one reproduces Task 7's saved B−A CAGR interval. With them, the full suite of 124 tests passes
(118 existing plus six new) in the rebuilt environment; see `test_execution.log` in that folder. `reproduce_project.py` copies these outputs but does not rebuild or compare them.
