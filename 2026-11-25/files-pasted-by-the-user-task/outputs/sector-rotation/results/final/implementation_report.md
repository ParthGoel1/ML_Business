# Task 8 implementation and verification report

Task 8 consolidates the completed Tasks 1–7. No new model family, feature, strategy, selection rule or post-evaluation tuning was introduced. The academic deliverables are prepared; the assignment has not been submitted.

## Findings

- LR achieved historical Precision@5 of 48.18% versus momentum's 45.91% (five additional hits out of 220 selections), but pooled AUC was 0.4983. Higher historical CAGR is not evidence of reliable discrimination.
- Validation-selected XGBoost volatility MAE was 5.862 percentage points versus recent persistence's 6.788, a 13.6% reduction. HAR Ridge had slightly lower evaluation MAE but was not retrospectively substituted. All approaches severely underpredicted the COVID shock.
- LR opportunity had gross CAGR 16.35%, annualized portfolio volatility 18.84%, Sharpe 0.799 and average quarterly turnover 57.81%. LR plus forecast risk had 10.20%, 12.86%, 0.671 and 47.44%, respectively: reduced risk and turnover with return sacrifice.
- The four-quarter-block LR-minus-momentum CAGR interval spans −7.67 to +11.12 percentage points around +2.73 points. Reported LR advantage intervals include zero; this statement does not apply to every separate risk-reduction interval.
- The defensible business use is transparent prospect and risk ranking under an assumed mandate. Dependence, vintage revisions, uncertain information availability, weak classification and research-selection effects limit claims.

## Presentation and documents

`results/final/presentation/industry_rotation_presentation.pptx` contains **11 main slides and 39 appendix slides**. The main script is timed to 720 seconds; Q&A is six minutes. All 50 slides have embedded speaker notes; the standalone notes and 60-question Q&A guide are beside the deck. `industry_rotation_presentation.pdf` exports the same 50 slides. Text, shapes and tables are editable; source-linked financial charts are images, with 17 PNG/SVG asset pairs.

All slide content was inspected at full-slide resolution. Feature-dictionary overlap and a wrapping cutoff-table label were corrected and re-rendered. The final PDF exported successfully. Dense technical material is in the appendix; actual presentation-device readability and timing still require team rehearsal.

Consolidated deliverables include the 19-section project summary, one-page overview, data and feature dictionaries, target definitions, all 11 strategies at three core cost rates (33 rows), model comparison, bootstrap table, three worked dates, limitations, references and submission checklist. The submission CSV is a clean inventory, not a public data release or duplicate archive.

## Reproduction and validation

Python **3.14.3**. Install `requirements-final.txt`, which extends the original pinned requirements. LibreOffice `soffice` on PATH is required for automatic PDF export.

Commands executed from the project root:

```bash
.venv/bin/python -m pip install python-pptx pymupdf
.venv/bin/python src/consolidate_project.py
MPLCONFIGDIR="$PWD/../../work/mpl" .venv/bin/python src/build_final_presentation.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip check
.venv/bin/python reproduce_project.py --use-local-data --full-rebuild --run-tests --output-dir ../../work/task8_full_reproduction
.venv/bin/python reproduce_project.py --use-local-data --frozen-experiment --run-tests --build-presentation --output-dir ../../work/task8_frozen_reproduction
.venv/bin/python src/build_submission_manifest.py
```

Each explicit output directory must be new; omit `--output-dir` for a fresh timestamped directory. Full rebuild reran the original prescribed experiments; frozen mode performed no fitting or selection. Both verified prediction, financial and bootstrap tables against the preserved vintage using `rtol=1e-8`, `atol=1e-10`. The final consolidation layer and presentation were additionally refreshed in the isolated copies after presentation edits. Current tests were rerun there. Receipts and logs are saved in this folder.

**112 distinct tests pass: 105 existing plus seven consolidation checks; zero final failures.** The original full run passed its then-existing 105 tests; adding the new deck test to that early copy exposed a missing deck manifest because it had not requested presentation generation. Building the presentation there resolved the prerequisite, after which all 112 passed. This was an artifact-order issue, not a model-result discrepancy.

`pip check` reports no broken requirements. SHA-256 comparison preserves **252 original data, source, test, notebook and result files**, with zero changes. README was intentionally extended. Cache-directory warnings from the environment were addressed with writable cache variables; they did not change results.

The verified data source is the preserved local vintage. Exact reproduction requires the corresponding raw/processed data and frozen research artifacts. Downloading the current source is an explicitly separate opt-in mode, documented but not run here; updated data can change results or trigger integrity checks.

## Remaining actions and limits

No missing source-data blocker, unresolved numerical mismatch, failed PDF export or final reproduction failure remains. Methodological references were checked against primary-source records; Corsi's direct publisher page could not be opened, but publisher search metadata verified the article. No full-text verification or data-redistribution license is claimed.

Public access does not establish redistribution permission. Source URLs, download metadata and checksums are supplied. The team must confirm the university's approved handling of datasets, assign actual speaker names, rehearse, check portal requirements and submit the permitted artifacts. No submission was made. Future research remains proposed only.

## Files modified

- `README.md`

## Files created

The paths below are exact repository-relative paths; the project root is the folder containing this report's `results/` directory.

- `SUBMISSION_CHECKLIST.md`
- `reproduce_project.py`
- `requirements-final.txt`
- `results/final/consolidation_execution.log`
- `results/final/data_sources.md`
- `results/final/dataset_summary.csv`
- `results/final/dependency_check.log`
- `results/final/feature_dictionary.csv`
- `results/final/final_strategy_performance.csv`
- `results/final/implementation_report.md`
- `results/final/industry_dictionary.csv`
- `results/final/limitations.md`
- `results/final/model_comparison.csv`
- `results/final/presentation/deck_manifest.json`
- `results/final/presentation/industry_rotation_presentation.pdf`
- `results/final/presentation/industry_rotation_presentation.pptx`
- `results/final/presentation/pdf_conversion.log`
- `results/final/presentation/presentation_qa_preparation.md`
- `results/final/presentation/presentation_slide_outline.md`
- `results/final/presentation/presentation_speaker_notes.md`
- `results/final/presentation/slide_sources.md`
- `results/final/presentation_assets/01_selection_problem.png`
- `results/final/presentation_assets/01_selection_problem.svg`
- `results/final/presentation_assets/02_temporal_timeline.png`
- `results/final/presentation_assets/02_temporal_timeline.svg`
- `results/final/presentation_assets/03_opportunity_ablation.png`
- `results/final/presentation_assets/03_opportunity_ablation.svg`
- `results/final/presentation_assets/04_classification.png`
- `results/final/presentation_assets/04_classification.svg`
- `results/final/presentation_assets/05_risk_error.png`
- `results/final/presentation_assets/05_risk_error.svg`
- `results/final/presentation_assets/06_risk_scatter.png`
- `results/final/presentation_assets/06_risk_scatter.svg`
- `results/final/presentation_assets/07_validation_weight.png`
- `results/final/presentation_assets/07_validation_weight.svg`
- `results/final/presentation_assets/08_wealth.png`
- `results/final/presentation_assets/08_wealth.svg`
- `results/final/presentation_assets/09_drawdowns.png`
- `results/final/presentation_assets/09_drawdowns.svg`
- `results/final/presentation_assets/10_risk_return.png`
- `results/final/presentation_assets/10_risk_return.svg`
- `results/final/presentation_assets/11_costs.png`
- `results/final/presentation_assets/11_costs.svg`
- `results/final/presentation_assets/12_shortlists.png`
- `results/final/presentation_assets/12_shortlists.svg`
- `results/final/presentation_assets/13_bootstrap.png`
- `results/final/presentation_assets/13_bootstrap.svg`
- `results/final/presentation_assets/14_subperiods.png`
- `results/final/presentation_assets/14_subperiods.svg`
- `results/final/presentation_assets/15_lr_contribution.png`
- `results/final/presentation_assets/15_lr_contribution.svg`
- `results/final/presentation_assets/16_roc.png`
- `results/final/presentation_assets/16_roc.svg`
- `results/final/presentation_assets/17_calibration.png`
- `results/final/presentation_assets/17_calibration.svg`
- `results/final/presentation_assets/asset_manifest.csv`
- `results/final/presentation_build.log`
- `results/final/preservation_check.json`
- `results/final/project_one_pager.md`
- `results/final/project_summary.md`
- `results/final/reconciliation_notes.md`
- `results/final/reproduction_frozen.log`
- `results/final/reproduction_frozen_tests.log`
- `results/final/reproduction_frozen_verification.json`
- `results/final/reproduction_full.log`
- `results/final/reproduction_full_tests.log`
- `results/final/reproduction_full_verification.json`
- `results/final/reproduction_help.txt`
- `results/final/research_findings.md`
- `results/final/robustness_summary.csv`
- `results/final/sources/Siccodes49.txt`
- `results/final/submission_manifest.csv`
- `results/final/target_definitions.md`
- `results/final/task8_validation.json`
- `results/final/test_execution.log`
- `results/final/validation_execution.log`
- `results/final/verified_references.csv`
- `results/final/worked_decision_example.md`
- `results/final/worked_shortlist_comparison.csv`
- `src/build_final_presentation.py`
- `src/build_submission_manifest.py`
- `src/consolidate_project.py`
- `tests/test_final_consolidation.py`
