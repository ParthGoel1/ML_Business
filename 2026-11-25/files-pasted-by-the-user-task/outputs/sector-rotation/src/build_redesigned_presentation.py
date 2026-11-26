"""Redesigned presentation from frozen results. Reads saved CSVs only; fits and selects nothing."""
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from deck_kit import *

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = RES / 'final/presentation_redesign'
NAME = 'industry_rotation_redesigned'
NAMES = {'A': 'Momentum', 'B': 'LR opportunity', 'C': 'Momentum + historical risk', 'D': 'LR + historical risk',
         'E': 'Momentum + forecast risk', 'F': 'LR + forecast risk', 'equal_weight': 'Equal-weight 49', 'market': 'Broad market',
         'xgboost': 'XGBoost opportunity', 'momentum_12_1': '12–1 momentum', 'risk_adjusted_momentum': 'Risk-adjusted momentum'}


def read(path, **k):
    return pd.read_csv(RES / path, **k)


def pc(v, d=2, sign=False):
    return f'{v * 100:{"+" if sign else ""}.{d}f}%'.replace('-', '−')


def pp(v, d=2):
    return f'{v * 100:+.{d}f}'.replace('-', '−')


def num(v, d=3, sign=False):
    return f'{v:{"+" if sign else ""}.{d}f}'.replace('-', '−')


# ------------------------------------------------------------------ data
monthly = read('risk_aware/monthly_portfolio_returns.csv', parse_dates=['date']).sort_values('date')
perf_all = read('final/final_strategy_performance.csv')
gross = perf_all[perf_all.cost_bps.eq(0)].set_index('strategy')
net25 = perf_all[perf_all.cost_bps.eq(25)].set_index('strategy')
clf = read('opportunity/classification_metrics.csv').set_index(['partition', 'model_id'])
val_pred = read('opportunity/validation_predictions.csv').query("model_id=='logistic_regression'")
ev_pred = read('opportunity/evaluation_predictions.csv')
base_val = val_pred.target_outperformance.mean()
base_ev = ev_pred[ev_pred.model_id.eq('logistic_regression')].target_outperformance.mean()
lam = read('risk_aware/validation_risk_weight_results.csv')
mom_val = lam[lam.strategy.eq('A') & lam.risk_weight.eq(0)].precision_at_5.iloc[0]
lam_mean = lam[lam.strategy.isin(list('CDEF'))].groupby('risk_weight').sharpe_ratio.mean()
risk = read('risk/regression_metrics.csv').query("partition=='historical_evaluation'").set_index('model')
XR = 'xgb_A_d2_n100_lr0.03'
risk_val = read('risk/regression_metrics.csv').query("partition=='validation'").set_index('model')
stress_risk = read('risk/stress_period_metrics.csv').set_index(['model', 'period'])
risk_pred = read('risk/evaluation_predictions.csv', parse_dates=['decision_date', 'target_end_date'])
boot = read('robustness/bootstrap_confidence_intervals.csv')
mk_int = read('diagnostic_market_benchmark/bootstrap_intervals.csv')
mk_sum = read('diagnostic_market_benchmark/summary.csv').set_index('cost_bps')
mk_year = read('diagnostic_market_benchmark/calendar_year_returns.csv').query('cost_bps==0')
loyo = read('diagnostic_market_benchmark/leave_one_year_out.csv').query('cost_bps==0').set_index('excluded_year')
worked = read('final/worked_shortlist_comparison.csv')
quarterly = read('risk_aware/quarterly_portfolio_returns.csv')
contrib = read('robustness/logistic_feature_contributions.csv')
dictionary = read('final/industry_dictionary.csv')
features = read('final/feature_dictionary.csv')
IND = dictionary.industry.tolist()
DESC = dictionary.set_index('industry').official_description.to_dict()
NOTES = []
ASSET_COUNT = {}


def wealth(s):
    r = monthly[monthly.strategy.eq(s)].gross_return.to_numpy()
    return (100 * np.concatenate([[1], np.cumprod(1 + r)])).tolist()


DATES = [datetime.date(2015, 1, 1)] + [d.date() for d in monthly[monthly.strategy.eq('market')].date]


def picks(date, s):
    g = worked[worked.decision_date.eq(date) & worked.strategy.eq(s) & worked.selected].sort_values('rank')
    return g.industry.tolist()


def qret(date, s):
    return quarterly[quarterly.decision_date.eq(date) & quarterly.strategy.eq(s)].gross_return.iloc[0]


def interval(frame, **k):
    m = np.logical_and.reduce([frame[a].eq(b) for a, b in k.items()])
    r = frame[m].iloc[0]
    return r.estimate, r.lower_95, r.upper_95


# ------------------------------------------------------------------ slides
prs, CONTENT, COVER = new_deck()


def slide(title, src, notes, seconds=None):
    s = prs.slides.add_slide(CONTENT)
    s.shapes.title.text = title
    source(s, src)
    remember(s, title, notes, seconds)
    return s


def remember(s, title, notes, seconds):
    s.notes_slide.notes_text_frame.text = (f'Suggested time: {seconds} seconds.\n\n' if seconds else '') + notes
    NOTES.append((title.replace('\n', ' '), notes, seconds))


def main_slides():
    # 1 ---------------------------------------------------------------- cover
    s = prs.slides.add_slide(COVER)
    s.shapes.title.text = 'Can machine learning choose 5 of 49 industries?'
    s.placeholders[1].text = 'Opportunity prediction and risk-aware selection for a concentrated US equity fund'
    grid49(s, 7.35, .95, .8, IND, picks('2014-12-31', 'B'), 'lr', gap=.07, size=11, dim='market', dim_text='white',
           description='Grid of 49 industries; the five chosen by the logistic regression on 31 December 2014 are lit')
    text(s, 7.35, 6.6, 5.6, .3, 'Lit: the model’s five picks on 31 December 2014', 12, 'hair')
    text(s, .75, 6.15, 6.1, .75, ['Machine Learning for Business Analytics · MS in AI · Plaksha University',
                                 'Historical simulation on research data. Not investment advice.'], 13, 'hair')
    remember(s, 'Can machine learning choose 5 of 49 industries?',
             'Imagine a concentrated US equity fund that can hold only five of 49 industries each quarter. That five-slot limit is our assumed business mandate. '
             'We ask whether machine learning chooses those five better than simple rules, and whether forecasting risk improves the decision. '
             'The lit tiles are one real decision from the study.', 20)

    # 2 ---------------------------------------------------------------- answer first
    est, lo, hi = interval(mk_int, cost_bps=0, block_quarters=4, metric='cagr')
    lr_auc, spear = clf.loc[('historical_evaluation', 'logistic_regression'), 'roc_auc'], risk.loc[XR, 'mean_quarterly_spearman']
    cut = 1 - risk.loc[XR, 'mae'] / risk.loc['persistence_63d', 'mae']
    s = slide('ML forecasts risk well, but does not reliably pick winners',
              'classification_metrics.csv; regression_metrics.csv; diagnostic_market_benchmark/bootstrap_intervals.csv. Evaluation 2015–2025, gross of costs.',
              f'Three numbers summarize the project. Opportunity prediction is close to a coin flip: pooled AUC {lr_auc:.3f}. Risk ranking is strong: {spear:.2f} rank correlation and {cut:.1%} lower error than persistence. '
              f'LR grew {est * 100:.2f} points a year faster than the market, but the 95 percent interval runs from {lo * 100:.1f} to {hi * 100:.1f}, so the lead is not established. The rest of the talk explains how we know.', 60)
    cols = [('Picking winners', f'{lr_auc:.3f}', 'AUC, where 0.5 is a coin flip', 'lr',
             [f'Top-five hit rate {pc(clf.loc[("historical_evaluation", "logistic_regression"), "mean_quarterly_precision_at_5"], 1)}, against {pc(base_ev, 1)} for a random pick',
              'XGBoost did no better than logistic regression', 'Ranking within a quarter is slightly positive (0.059) but noisy']),
            ('Forecasting risk', f'{spear:.2f}', 'rank correlation with realized risk', 'risk',
             [f'{pc(cut, 1)} lower error than assuming recent volatility continues', 'Simple HAR regression is equally good',
              f'COVID was missed: average forecast {abs(stress_risk.loc[(XR, "COVID 2020Q1"), "mean_prediction_error"]) * 100:.0f} points too low']),
            ('Beating the market', f'{pp(est)} pp', f'a year, 95% interval {pp(lo, 1)} to {pp(hi, 1)}', 'deep',
             ['LR grew 16.35% a year; the market grew 13.32%', 'The interval includes zero: not established', 'Without 2022, LR falls behind the market'])]
    for i, (h, n, l, c, b) in enumerate(cols):
        x = .6 + i * 4.1
        card(s, x, 1.65, 3.9, 4.2)
        text(s, x + .25, 1.83, 3.4, .35, h, 16, 'deep', True)
        text(s, x + .25, 2.22, 3.4, .8, n, 44, c, True)
        text(s, x + .25, 3.05, 3.4, .55, l, 14, 'market')
        text(s, x + .25, 3.68, 3.42, 2.1, bullets(b), 14, space=6)
    card(s, .6, 6.05, 12.1, .8, 'deep')
    text(s, .85, 6.05, 11.6, .8, [[('So what: ', {'b': True, 'color': 'lr'}), ('use ML here as a transparent screening and risk tool. Better predictions did not automatically become better investments.', {})]],
         16, 'white', anchor=MSO_ANCHOR.MIDDLE)

    # 3 ---------------------------------------------------------------- problem
    s = slide('Five slots, 49 industries, one ranking every quarter',
              'project_one_pager.md; baseline_summary.md. The five-slot mandate is an assumption of the study.',
              'The decision repeats every quarter. At quarter end we look only at past data, score all 49 industries, buy the top five at twenty percent each, and hold for three months while weights drift. '
              'Costs are charged on turnover. Three research questions follow: can ML pick winners, can it forecast risk, and does combining the two improve the outcome.', 40)
    steps = [('1', 'Look back', 'Use only returns and factors known at quarter end'), ('2', 'Score', 'Rate all 49 industries on opportunity and risk'),
             ('3', 'Select', 'Buy the top five, 20% of capital each'), ('4', 'Hold', 'Three months, weights drift, then repeat')]
    for i, (n, h, d) in enumerate(steps):
        x = .6 + i * 3.1
        card(s, x, 1.65, 2.8, 1.75)
        rect(s, x + .2, 1.85, .5, .5, 'deep', MSO_SHAPE.OVAL, 'Step')
        text(s, x + .2, 1.85, .5, .5, n, 16, 'white', True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(s, x + .85, 1.85, 1.85, .5, h, 18, 'deep', True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + .2, 2.5, 2.42, .85, d, 14)
        if i < 3:
            rect(s, x + 2.85, 2.42, .17, .22, 'lr', MSO_SHAPE.ISOSCELES_TRIANGLE, 'Arrow').rotation = 90
    table(s, .6, 3.75, [1.75, 4.35], [['Rule', 'Setting in this study'], ['Universe', '49 US industry research portfolios'], ['Capacity', 'Five long-only positions, 20% each'],
                                     ['Frequency', 'Quarterly: 44 evaluation decisions'], ['Costs', '0, 10 and 25 bps on one-way turnover'],
                                     ['Benchmarks', 'Six-month momentum, equal-weight, market']], .44, 14, align=['l', 'l'])
    text(s, 7.0, 3.75, 5.6, .35, 'Three questions', 16, 'deep', True)
    for i, (h, d, c) in enumerate([('Can ML pick winners?', 'Predict which industries beat the market next quarter', 'lr'),
                                   ('Can ML forecast risk?', 'Predict each industry’s next-quarter volatility', 'risk'),
                                   ('Does combining them pay?', 'Blend both rankings and compare portfolios', 'deep')]):
        y = 4.2 + i * .86
        rect(s, 7.0, y + .05, .62, .62, c, MSO_SHAPE.OVAL, 'Question')
        text(s, 7.0, y + .05, .62, .62, 'Q' + str(i + 1), 14, 'white', True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(s, 7.85, y, 4.85, .75, [[(h, {'b': True, 'size': 16})], d], 14, anchor=MSO_ANCHOR.MIDDLE, space=1)

    # 4 ---------------------------------------------------------------- data and split
    s = slide('Models learn from 1990–2014 and are judged on 2015–2025',
              'features/split_summary.csv; data_sources.md. Kenneth French Data Library, September 2026 vintage.',
              'Four public datasets give 21,168 industry-month rows. Candidates train on outcomes through 2009, are selected on twenty validation quarters, then refit and frozen for 44 evaluation quarters. '
              'Rows whose three-month outcome crosses a boundary are removed. The evaluation period had been viewed for baselines, so we call it historical evaluation, not a pristine holdout.', 60)
    y0, x0, total = 1.75, .6, 12.1
    span = lambda a, b: (x0 + (a - 1990) / 36 * total, (b - a) / 36 * total)
    for a, b, c, h, d in [(1990, 2010, 'deep', 'Train', '11,613 monthly rows'), (2010, 2015, 'risk', 'Validate', '20 quarters'), (2015, 2026, 'lr', 'Evaluate (frozen)', '44 quarters · 2,156 rows')]:
        x, w = span(a, b)
        rect(s, x, y0, w - .05, .95, c, name=h)
        text(s, x, y0, w - .05, .95, [[(h, {'b': True, 'size': 16})], d], 13, 'white', align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space=1)
    for yr in (1990, 2010, 2015, 2026):
        x = span(yr, yr)[0]
        text(s, x - .5 if 1990 < yr < 2026 else (x if yr == 1990 else x - 1), y0 + 1.0, 1, .25, str(yr) if yr < 2026 else 'end 2025', 12, 'market',
             align={1990: PP_ALIGN.LEFT, 2026: PP_ALIGN.RIGHT}.get(yr, PP_ALIGN.CENTER))
    table(s, .6, 3.25, [2.75, 1.0, 2.55], [['Kenneth French file', 'Rows', 'Used for'], ['49 industries, monthly', '1,203', 'Momentum, returns'], ['49 industries, daily', '26,338', 'Volatility, beta'],
                                       ['Market factors, monthly', '1,203', 'Benchmark, SMB, HML'], ['Market factors, daily', '26,338', 'Beta, market risk']], .42, 14, align=['l', 'r', 'l'])
    text(s, .6, 5.5, 6.3, 1.4, [[('1926–2026', {'b': True}), (' source history; pre-1990 data only feeds lookbacks', {})],
                               [('No gaps', {'b': True}), (' in monthly industry returns since 1990; nothing imputed', {})],
                               [('21,168', {'b': True}), (' monthly and ', {}), ('7,056', {'b': True}), (' quarterly panel rows', {})]], 14, space=6)
    panel(s, 7.25, 3.25, 5.45, 3.55, 'How we kept the future out', bullets(
        ['Features end at the decision date; outcomes follow it', 'Rows straddling a split are purged (196 monthly rows)',
         'No outcome after December 2025 is used (147 rows excluded)', 'Scaling and encoding are fit on development rows only',
         'Settings chosen on validation, then models frozen with checksums', 'No random splits: industries share shocks, labels overlap']), space=6)

    # 5 ---------------------------------------------------------------- features
    ship = worked[worked.decision_date.eq('2014-12-31') & worked.strategy.eq('B') & worked.industry.eq('Ships')].iloc[0]
    s = slide('Fifteen inputs per industry, two targets one quarter ahead',
              'feature_dictionary.csv; target_definitions.md; worked_shortlist_comparison.csv (Ships = shipbuilding and railroad equipment).',
              'Fourteen numbers plus industry identity describe each industry at month end. Two targets look forward three months: a yes or no for beating the market, and realized volatility. '
              f'The example is real: Ships at December 2014 had weak six-month momentum but strong 12–1 momentum and high volatility. The model gave it {ship.predicted_probability:.1%}, the highest of 49. '
              f'It then returned {ship.future_industry_return_3m:.1%} against the market’s {ship.future_market_return_3m:.1%}.', 60)
    groups = [('Momentum', 'lr', '1-month, 6-month and 12–1 month compounded returns', '3'), ('Industry risk', 'risk', '21-, 63- and 252-day volatility, 21/252 ratio, 252-day drawdown, 252-day beta', '6'),
              ('Market context', 'mom', '3-month market return, 63-day market volatility, breadth, size (SMB) and value (HML) spreads', '5'), ('Identity', 'xgb', 'Which of the 49 industries it is (one-hot encoded)', '1')]
    for i, (h, c, d, n) in enumerate(groups):
        y = 1.65 + i * 1.28
        card(s, .6, y, 5.2, 1.14)
        rect(s, .78, y + .22, .7, .7, c, MSO_SHAPE.OVAL, 'Count')
        text(s, .78, y + .22, .7, .7, n, 20, 'white', True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(s, 1.7, y + .08, 4.0, 1.0, [[(h, {'b': True, 'size': 16, 'color': 'deep'})], d], 14, anchor=MSO_ANCHOR.MIDDLE, space=1)
    table(s, 6.15, 1.65, [1.6, 2.5, 2.45], [['', 'Opportunity', 'Risk'], ['Target', 'Beats the market over the next 3 months? (1 / 0)', 'Daily volatility over the next 3 months, annualized'],
                                          ['Candidates', '12 logistic regressions, 24 XGBoost', '4 HAR-style, 16 XGBoost, 2 persistence'], ['Selected on', 'Top-five hit rate', 'Mean absolute error'],
                                          ['Chosen model', 'Logistic regression, 8 inputs, C = 0.01', 'XGBoost, 3 volatility inputs, depth 2']], size=14, align=['l', 'l', 'l'], wrap_h=[.38, .58, .58, .38, .58])
    card(s, 6.15, 4.4, 6.55, 2.37, 'deep')
    text(s, 6.4, 4.52, 6.1, .35, 'A real row: Ships, 31 December 2014', 16, 'white', True)
    vals = [('6-mo. momentum', pc(ship.momentum_6m, 1)), ('12–1 momentum', pc(ship.momentum_12_1, 1)), ('63-day volatility', pc(ship.volatility_63d, 1)), ('Beta', f'{ship.beta_252d:.2f}')]
    for i, (l, v) in enumerate(vals):
        text(s, 6.4 + i * 1.55, 4.95, 1.5, .4, v, 20, 'white', True)
        text(s, 6.4 + i * 1.55, 5.35, 1.5, .3, l, 12, 'hair')
    text(s, 6.4, 5.78, 6.1, .95, [[('Predicted: ', {'color': 'hair'}), (f'{ship.predicted_probability:.1%} chance of beating the market (1st of 49), {ship.predicted_volatility:.1%} volatility', {'b': True})],
                                [('Happened: ', {'color': 'hair'}), (f'returned {pc(ship.future_industry_return_3m, 1, True)} against {pc(ship.future_market_return_3m, 1, True)}, {ship.target_volatility_3m:.1%} volatility', {'b': True})]], 14, 'white', space=4)

    # 6 ---------------------------------------------------------------- baseline
    g = gross
    s = slide('Momentum barely beat the market, with far more risk',
              'risk_aware/monthly_portfolio_returns.csv; final_strategy_performance.csv. Gross of costs, common start January 2015.',
              f'Momentum means recent winners may keep winning. It grew {g.loc["A", "cagr"]:.2%} a year against {g.loc["market", "cagr"]:.2%} for the market, but with {g.loc["A", "annualized_volatility"]:.1%} volatility against {g.loc["market", "annualized_volatility"]:.1%}. '
              f'Its Sharpe ratio was lower, and only {g.loc["A", "precision_at_5"]:.1%} of its picks beat the market, slightly below a random pick. It is an honest benchmark to beat.', 50)
    text(s, .6, 1.6, 7.3, .3, 'Growth of $100, January 2015 to December 2025', 14, 'deep', True)
    line_chart(s, .6, 1.9, 7.4, 4.95, DATES, [(NAMES[k], wealth(k)) for k in ['A', 'market', 'equal_weight']], ['mom', 'ink', 'market'], '$0', dates=True, lo=50, hi=450, major=100, right=.2,
               end_labels=[[f'Momentum ${wealth("A")[-1]:.0f}', ' '], [' ', f'Market ${wealth("market")[-1]:.0f}'], f'Equal-weight ${wealth("equal_weight")[-1]:.0f}'], label_positions=None, description='Growth of 100 dollars for momentum, the market and equal weight')
    rows = [['', 'Momentum', 'Equal-wt', 'Market']] + [[l] + [f(g.loc[k, c]) for k in ['A', 'equal_weight', 'market']] for l, c, f in [
        ('Growth a year', 'cagr', pc), ('Volatility', 'annualized_volatility', pc), ('Sharpe ratio', 'sharpe_ratio', num), ('Worst fall', 'maximum_drawdown', lambda v: pc(v, 1))]]
    rows += [['Top-5 hit rate', pc(g.loc['A', 'precision_at_5'], 1), pc(base_ev, 1) + '*', '']]
    table(s, 8.3, 1.65, [1.4, 1.15, .95, .9], rows, .42, 13, 11)
    text(s, 8.3, 4.25, 4.4, .3, '* share of all 49 industries that beat the market', 11, 'market')
    panel(s, 8.3, 4.65, 4.4, 2.15, 'How the rule works', bullets(['Compound each industry’s last six months', 'Buy the top five at 20% each', 'Hold three months, then re-rank',
                                                              f'Replaces {pc(g.loc["A", "average_quarterly_turnover"], 0)} of the portfolio a quarter']), space=3)

    # 7 ---------------------------------------------------------------- opportunity
    lrv, lre, xv, xe = [clf.loc[k] for k in [('validation', 'logistic_regression'), ('historical_evaluation', 'logistic_regression'), ('validation', 'xgboost'), ('historical_evaluation', 'xgboost')]]
    P5 = 'mean_quarterly_precision_at_5'
    s = slide('Picking winners: strong in validation, near chance after',
              'opportunity/classification_metrics.csv; validation and evaluation predictions. Validation 2010–2014 (20 quarters); evaluation 2015–2025 (44 quarters).',
              f'We tested 36 predefined candidates. Validation chose a strongly regularized logistic regression with eight inputs. Its top-five hit rate was {lrv[P5]:.0%} in validation but {lre[P5]:.1%} in evaluation. '
              f'A random pick would hit {base_ev:.1%}. That is about four extra hits in 220 selections. Pooled AUC is {lre.roc_auc:.3f}. The within-quarter rank correlation stayed near 0.06 in both periods, which suggests a small signal, and that hit rate was a noisy way to choose a model.', 70)
    text(s, .6, 1.6, 7.2, .3, 'Share of the five picks that beat the market', 14, 'deep', True)
    bar_chart(s, .6, 1.9, 7.2, 3.75, ['Validation 2010–14', 'Evaluation 2015–25'], [('Logistic regression', [lrv[P5], lre[P5]]), ('XGBoost', [xv[P5], xe[P5]]), ('Momentum', [mom_val, g.loc['A', 'precision_at_5']]), ('Random pick', [base_val, base_ev])],
              ['lr', 'xgb', 'mom', 'hair'], '0%', '0.0%', lo=0, hi=.75, gap=55, description='Top-five hit rates in validation and evaluation', label_size=12, size=12)
    table(s, 8.15, 1.65, [2.2, 1.18, 1.18], [['Evaluation metric', 'LR', 'XGBoost'], ['Pooled AUC', num(lre.roc_auc), num(xe.roc_auc)], ['Within-quarter AUC', num(lre.mean_quarterly_roc_auc), num(xe.mean_quarterly_roc_auc)],
                                            ['Rank correlation', num(lre.mean_quarterly_spearman), num(xe.mean_quarterly_spearman)], ['Hits out of 220', int(lre.top5_hits), int(xe.top5_hits)], ['Accuracy', pc(lre.accuracy, 1), pc(xe.accuracy, 1)]], .4, 14, 13)
    panel(s, 8.15, 4.3, 4.55, 2.5, 'What this tells us', bullets([f'{int(lre.top5_hits)} hits against about {base_ev * 220:.0f} expected from random picks', 'Adding market context lowered the validation hit rate (63% to 58%)',
                                                              f'Rank correlation held: {lrv.mean_quarterly_spearman:.3f} then {lre.mean_quarterly_spearman:.3f}', 'Probabilities are overconfident']), space=4)
    card(s, .6, 5.85, 7.2, .95, 'deep')
    text(s, .85, 5.85, 6.75, .95, 'The best of 36 candidates on 20 quarters looked better than it was: 63% in validation became 48%', 15, 'white', True, anchor=MSO_ANCHOR.MIDDLE)

    # 8 ---------------------------------------------------------------- risk
    s = slide('Forecasting risk works, until an unexpected shock',
              'risk/regression_metrics.csv; stress_period_metrics.csv; evaluation_predictions.csv. 2,156 industry-quarter forecasts.',
              f'Volatility clusters, so recent risk is informative. XGBoost, using three volatility horizons, cuts error from {risk.loc["persistence_63d", "mae_percentage_points"]:.2f} to {risk.loc[XR, "mae_percentage_points"]:.2f} points, {cut:.1%} lower. '
              f'HAR Ridge is slightly better in evaluation, but XGBoost won validation and stays preferred. Ranking correlation is {spear:.2f}. In the scatter, the COVID quarter sits far to the right: every industry was under-forecast, by {abs(stress_risk.loc[(XR, "COVID 2020Q1"), "mean_prediction_error"]) * 100:.0f} points on average.', 75)
    text(s, .6, 1.6, 4.6, .3, 'Average error, percentage points of volatility', 14, 'deep', True)
    order = ['persistence_252d', 'persistence_63d', XR, 'har_ridge_10']
    bar_chart(s, .6, 1.9, 4.7, 2.75, ['Long-term persistence', 'Recent persistence', 'XGBoost (chosen)', 'HAR Ridge'], [('MAE', [risk.loc[m, 'mae_percentage_points'] for m in order])], ['hair'], '0.0', '0.00', horizontal=True, gap=45, lo=0, hi=8.6,
              point_colors=['hair', 'hair', 'risk', 'market'], description='Evaluation mean absolute error by approach', size=12, label_size=12)
    for i, (n, l) in enumerate([(f'{pc(cut, 1)}', 'lower error than recent persistence'), (f'{spear:.2f}', 'rank correlation each quarter'),
                                (f'{num(stress_risk.loc[(XR, "COVID 2020Q1"), "mean_prediction_error"] * 100, 1)} pp', 'average COVID-quarter error')]):
        text(s, .6, 4.8 + i * .7, 1.75, .6, n, 24, ['risk', 'risk', 'lr'][i], True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 2.4, 4.8 + i * .7, 2.9, .6, l, 14, anchor=MSO_ANCHOR.MIDDLE)
    xg = risk_pred[risk_pred.model.eq(XR)]
    cov = xg.target_end_date.eq('2020-03-31')
    pts = lambda f: list(zip((f.predicted_volatility * 100).round(2), (f.actual_volatility * 100).round(2)))
    text(s, 5.7, 1.6, 7, .3, 'Forecast against realized volatility, each dot one industry-quarter', 14, 'deep', True)
    xy_chart(s, 5.7, 1.9, 7.0, 4.95, [dict(name='Other quarters', points=pts(xg[~cov]), color='risk', marker_size=3), dict(name='COVID, 2020 Q1', points=pts(xg[cov]), color='lr', marker_size=6),
                                    dict(name='Perfect forecast', points=[(0, 0), (60, 60)], color='market', line=1.25, dash=True)], 'Forecast volatility (%)', 'Realized volatility (%)', (0, 60), (0, 120), description='Scatter of forecast against realized volatility with the COVID quarter highlighted', legend=True, x_major=10, y_major=20)

    # 9 ---------------------------------------------------------------- decision rule
    s = slide('Two forecasts, one ranking: 75% of the weight is risk',
              'risk_aware/validation_risk_weight_results.csv; selected_risk_weight.json. Validation 2010–2014, net of 25 bps.',
              f'We convert opportunity and risk into percentiles across the 49 industries and take a weighted average. Validation chose a risk weight of 0.75, the top of the grid we allowed, because net Sharpe rose at every step: {", ".join(f"{v:.2f}" for v in lam_mean)}. '
              'Six strategies cross two opportunity signals with no risk control, historical risk or forecast risk. This is a ranking heuristic: it drops magnitudes and ignores how industries move together.', 60)
    card(s, .6, 1.65, 12.1, 1.15, 'deep')
    text(s, .6, 1.65, 12.1, 1.15, [[('Score  =  ', {'color': 'hair'}), ('25%', {'color': 'lr', 'b': True, 'size': 26}), (' × opportunity percentile   +   ', {}), ('75%', {'color': 'lr', 'b': True, 'size': 26}), (' × low-risk percentile', {})]], 20, 'white', align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, .6, 3.0, 5.6, .3, 'Validation net Sharpe by risk weight (mean of C–F)', 14, 'deep', True)
    bar_chart(s, .6, 3.3, 5.6, 3.5, ['0 (no risk)', '0.10', '0.25', '0.50', '0.75'], [('Sharpe', lam_mean.tolist())], ['hair'], '0.0', '0.00', lo=0, hi=1.95, gap=45, point_colors=['hair', 'hair', 'hair', 'hair', 'lr'],
              description='Mean validation net Sharpe ratio by risk weight', size=12, label_size=13)
    text(s, 6.6, 3.0, 6.1, .3, 'Six strategies: two signals by three risk settings', 14, 'deep', True)
    table(s, 6.6, 3.35, [1.75, 1.35, 1.5, 1.5], [['Opportunity', 'No risk', 'Past risk', 'Forecast risk'], ['Momentum', 'A', 'C', 'E'], ['LR probability', 'B', 'D', 'F']], .46, 14, 13, align=['l', 'c', 'c', 'c'])
    text(s, 6.6, 4.95, 6.1, 1.9, bullets(['0.75 is the largest weight we tested, so the true optimum may lie beyond it', 'Chosen on only 20 validation quarters, 2010–2014', 'Percentiles discard magnitudes: first and second may be far apart or almost tied',
                                        'Industries are scored one at a time; correlations between them are ignored']), 14, space=5)

    # 10 --------------------------------------------------------------- worked decision
    d = '2014-12-31'
    s = slide('One real decision: 49 industries, three shortlists',
              'worked_shortlist_comparison.csv; quarterly_portfolio_returns.csv. Decision 31 December 2014; outcome January–March 2015, gross.',
              'At December 2014, momentum picked Transportation, Retail, Apparel, Defense and Healthcare. LR kept three and swapped in Ships and measuring equipment. '
              'Adding risk changes almost everything: Retail returns, joined by food, beer, consumer goods and restaurants. The quarter that followed favored LR, but one quarter proves nothing; it only shows what each rule does.', 60)
    for i, (k, c, sub) in enumerate([('A', 'mom', 'Recent winners'), ('B', 'lr', 'Highest probability of beating the market'), ('F', 'risk', '25% probability, 75% low forecast risk')]):
        x = .6 + i * 4.13
        text(s, x, 1.55, 3.85, .3, [[(NAMES[k], {'b': True, 'size': 16, 'color': c})]])
        text(s, x, 1.87, 3.85, .28, sub, 13, 'market')
        grid49(s, x, 2.22, .5, IND, picks(d, k), c, size=9, description=f'{NAMES[k]} picks: ' + ', '.join(picks(d, k)))
        text(s, x, 5.82, 3.75, .5, ', '.join({'Shipbuilding, Railroad Equipment': 'Ships & rail', 'Measuring and Control Equipment': 'Measuring equip.', 'Restaurants, Hotels, Motels': 'Restaurants', 'Food Products': 'Food', 'Consumer Goods': 'Household', 'Beer & Liquor': 'Beer'}.get(DESC[n], DESC[n]) for n in picks(d, k)), 12)
        text(s, x, 6.36, 3.75, .5, [[(pc(qret(d, k), 2, True), {'b': True, 'size': 22, 'color': c}), (f'  next quarter (market {pc(qret(d, "market"), 2, True)})', {'size': 13, 'color': 'market'})]], anchor=MSO_ANCHOR.MIDDLE)

    # 11 --------------------------------------------------------------- results
    keys = ['A', 'B', 'C', 'D', 'E', 'F', 'xgboost', 'equal_weight', 'market']
    volcut, grcut = 1 - g.loc['F', 'annualized_volatility'] / g.loc['B', 'annualized_volatility'], 1 - g.loc['F', 'cagr'] / g.loc['B', 'cagr']
    s = slide('Risk control cut volatility by a third, growth by more',
              'final_strategy_performance.csv. January 2015–December 2025, common cash start. Growth net of 25 bps shown separately; the market carries no modeled cost.',
              f'LR alone grew fastest: {g.loc["B", "cagr"]:.2%} with a Sharpe of {g.loc["B", "sharpe_ratio"]:.3f}. Adding forecast risk cut volatility by {volcut:.0%} but growth by {grcut:.0%}, so Sharpe fell to {g.loc["F", "sharpe_ratio"]:.3f}. '
              f'Every risk-aware version trails the market on both growth and Sharpe. They did what they were told, reduce risk, but the return given up was larger than the risk saved.', 75)
    text(s, .6, 1.6, 5.6, .3, 'Growth against volatility', 14, 'deep', True)
    ser = []
    for k, c in [('A', 'mom'), ('B', 'lr'), ('C', 'mom'), ('D', 'lr'), ('E', 'mom'), ('F', 'risk'), ('xgboost', 'xgb'), ('equal_weight', 'market'), ('market', 'ink')]:
        ser.append(dict(name=NAMES[k], points=[(round(g.loc[k, 'annualized_volatility'] * 100, 2), round(g.loc[k, 'cagr'] * 100, 2))], color=c, marker_size=11,
                        labels=[{'A': 'A Momentum', 'B': 'B LR', 'F': 'F', 'C': 'C', 'D': 'D', 'E': 'E', 'xgboost': 'XGBoost', 'equal_weight': 'Equal', 'market': 'Market'}[k]],
                        label_position=XL_LABEL_POSITION.BELOW if k in ('xgboost', 'E') else XL_LABEL_POSITION.ABOVE))
    xy_chart(s, .6, 1.9, 4.75, 4.0, ser, 'Volatility (% a year)', 'Growth (% a year)', (12, 23), (6, 18), description='Scatter of growth against volatility for nine portfolios', x_major=2, y_major=2)
    rows = [['Strategy', 'Growth', 'Net 25 bps', 'Volatility', 'Sharpe', 'Worst fall', 'Turn.']]
    for k in keys:
        rows.append([(k + '  ' if len(k) == 1 else '') + NAMES[k].replace('historical', 'past').replace('Momentum + forecast', 'Mom. + forecast').replace('Momentum + past', 'Mom. + past'), pc(g.loc[k, 'cagr']), pc(net25.loc[k, 'cagr']), pc(g.loc[k, 'annualized_volatility']), num(g.loc[k, 'sharpe_ratio']), pc(g.loc[k, 'maximum_drawdown'], 1), '' if pd.isna(g.loc[k, 'average_quarterly_turnover']) else pc(g.loc[k, 'average_quarterly_turnover'], 0)])
    table(s, 5.5, 1.6, [2.3, .78, .95, .88, .72, .85, .72], rows, .42, 12, 10, highlight=[2, 6, 9])
    card(s, .6, 6.05, 12.1, .8, 'deep')
    text(s, .85, 6.05, 11.6, .8, [[('F against B: ', {'b': True, 'color': 'lr'}), (f'volatility −{volcut:.0%}, growth −{grcut:.0%}, turnover {g.loc["B", "average_quarterly_turnover"]:.0%} to {g.loc["F", "average_quarterly_turnover"]:.0%}. All four risk-aware strategies trail the market on growth and Sharpe.', {})]], 15, 'white', anchor=MSO_ANCHOR.MIDDLE)

    # 12 --------------------------------------------------------------- market test
    s = slide('LR led the market, but the lead is unproven',
              'diagnostic_market_benchmark; robustness/bootstrap_confidence_intervals.csv. Paired moving-block bootstrap, 10,000 draws, four-quarter blocks. Exploratory.',
              f'The natural question is whether LR beats the market. It led by {est * 100:.2f} points a year, but the interval runs from {lo * 100:.1f} to {hi * 100:.1f}. '
              f'2022 alone contributed a 36-point lead, when the model held coal and oil while the market fell. Leave that year out and LR trails, {loyo.loc["2022", "lr_cagr"]:.2%} to {loyo.loc["2022", "market_cagr"]:.2%}; leave out any other single year and it stays 1.8 to 5.3 points ahead. We designed this check after seeing the results, so it is exploratory. Zero in the interval does not prove there is no edge; 44 quarters are simply too few.', 60)
    text(s, .6, 1.6, 6, .3, 'LR minus market, percentage points by year', 14, 'deep', True)
    diff = (mk_year.difference * 100).round(1).tolist()
    signed_bars(s, .6, 1.9, 6.0, 4.0, mk_year.year.astype(str).tolist(), diff, number='0', label_number='+0.0;−0.0', lo=-25, hi=42, gap=35, description='Annual LR return minus market return', size=12, label_size=11)
    text(s, 6.95, 1.6, 5.8, .3, 'Growth difference a year, with 95% interval (pp)', 14, 'deep', True)
    fr = []
    for l, f, kw, c in [('LR − market, gross', mk_int, dict(cost_bps=0, block_quarters=4, metric='cagr'), 'lr'), ('LR − market, 25 bps', mk_int, dict(cost_bps=25, block_quarters=4, metric='cagr'), 'lr'),
                        ('LR − momentum', boot, dict(comparison='B-A', cost_bps=0, block_quarters=4, metric='cagr'), 'mom'), ('F − LR', boot, dict(comparison='F-B', cost_bps=0, block_quarters=4, metric='cagr'), 'risk')]:
        fr.append((l, *[v * 100 for v in interval(f, **kw)], c))
    forest(s, 6.95, 2.05, 5.75, fr, -15, 15, [-10, 0, 10], 'pp', label_w=1.95, value_w=1.75, row_h=.66)
    text(s, 6.95, 5.15, 5.75, .7, 'Every interval includes zero. LR’s higher volatility (+3.30 pp) is the only LR-versus-market difference whose interval does not.', 14)
    for i, (n, l) in enumerate([(f'{int(mk_sum.loc[0, "quarters_beating_market"])} of 44', 'quarters ahead of the market'), (f'{int((mk_year.difference > 0).sum())} of 11', 'years ahead of the market'), (f'{pp(loyo.loc["2022", "cagr_difference"])} pp', 'growth gap without 2022'), (num(mk_sum.loc[25, 'sharpe_ratio_estimate'], 3, True), 'Sharpe gap after 25 bps')]):
        x = .6 + i * 3.07
        card(s, x, 6.02, 2.87, .85)
        text(s, x + .15, 6.02, 1.22, .85, n, 17, 'deep', True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 1.4, 6.02, 1.4, .85, l, 12, anchor=MSO_ANCHOR.MIDDLE)

    # 13 --------------------------------------------------------------- close
    s = prs.slides.add_slide(COVER)
    s.shapes.title.text = 'ML is decision support, not a crystal ball'
    t = s.shapes.title
    t.text_frame.paragraphs[0].runs[0].font.size = Pt(34)
    t.left, t.top, t.width, t.height = Inches(.75), Inches(.6), Inches(11.8), Inches(.8)
    sub = s.placeholders[1]
    sub._element.getparent().remove(sub._element)
    for i, (h, b) in enumerate([('What we learned', ['Risk is forecastable; relative winners barely are', 'Simple models kept up with complex ones', 'A better forecast can still make a worse portfolio', 'Validation wins shrink when few quarters decide']),
                                ('What we cannot claim', ['That LR beats the market or momentum reliably', 'That forecasts protect against shocks', 'That these research portfolios can be traded', 'That 2015–2025 is an untouched holdout']),
                                ('What comes next', ['Test the frozen model once on unused 1970–1989 data', 'Predict return ranks; select on rank correlation', 'Retrain as time passes; add valuation inputs', 'Hold more industries; use forecasts to size positions'])]):
        x = .75 + i * 4.0
        card(s, x, 1.75, 3.8, 4.1, 'white')
        text(s, x + .25, 1.95, 3.3, .4, h, 20, ['risk', 'lr', 'deep'][i], True, font=HEAD)
        text(s, x + .25, 2.5, 3.35, 3.3, bullets(b), 16, space=9)
    text(s, .75, 6.15, 11.8, .7, ['The defensible use: a transparent shortlist and risk ranking, with its uncertainty shown.', 'Next steps are proposals; none has been run.'], 15, 'white', space=2)
    remember(s, 'ML is decision support, not a crystal ball', 'Risk was forecastable, winners barely were, and a better forecast did not guarantee a better portfolio. We do not claim a market-beating strategy. '
             'The next step we would take is a single test of the frozen model on 1970 to 1989 data that the project has never used for modeling. Thank you; the appendix supports questions.', 30)


def appendix():
    s = prs.slides.add_slide(COVER)
    s.shapes.title.text = 'Appendix'
    s.placeholders[1].text = 'Methods, full results and diagnostics for questions'
    s.placeholders[1].left, s.placeholders[1].top, s.placeholders[1].width, s.placeholders[1].height = Inches(.75), Inches(2.3), Inches(6.1), Inches(.8)
    grid49(s, 7.35, .95, .8, IND, picks('2014-12-31', 'F'), 'risk', gap=.07, size=11, dim='market', dim_text='white', description='Grid of 49 industries with the LR plus forecast risk picks of 31 December 2014 lit')
    text(s, 7.35, 6.6, 5.6, .3, 'Lit: LR + forecast risk picks on 31 December 2014', 12, 'hair')
    text(s, .75, 5.2, 6.1, 1.7, ['Data and features  A1–A3', 'Models and validation  A4–A8', 'Portfolios and robustness  A9–A16', 'Limits and sources  A17–A18'], 15, 'hair')
    remember(s, 'Appendix', 'Backup slides for questions.', None)

    # A1
    s = slide('A1 · The 49 industries', 'industry_dictionary.csv; official Siccodes49 definitions, Kenneth French Data Library.', 'All 49 industries with the short codes used throughout the deck.')
    for i, n in enumerate(IND):
        x, y = .6 + (i // 13) * 3.05, 1.6 + (i % 13) * .41
        rect(s, x, y, .68, .33, 'deep', name=n)
        text(s, x, y, .68, .33, n, 11, 'white', True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        text(s, x + .78, y, 2.22, .33, {'Non-Metallic and Industrial Metal Mining': 'Metal and other mining', 'Shipbuilding, Railroad Equipment': 'Shipbuilding, rail equip.', 'Rubber and Plastic Products': 'Rubber and plastics', 'Measuring and Control Equipment': 'Measuring equipment', 'Restaurants, Hotels, Motels': 'Restaurants and hotels', 'Petroleum and Natural Gas': 'Petroleum and gas'}.get(DESC[n], DESC[n]), 12, anchor=MSO_ANCHOR.MIDDLE)

    # A2
    s = slide('A2 · All 15 features and who uses them', 'final/feature_dictionary.csv. Selected models use 8 (LR) and 3 (risk XGBoost) raw inputs.', 'Feature definitions. A tick means the selected model uses the input.')
    windows = {'momentum_1m': ('Return of the decision month', '1 month'), 'momentum_6m': ('Compounded return, t−5 to t', '6 months'), 'momentum_12_1': ('Compounded return, t−11 to t−1', '11 months'),
               'volatility_21d': ('Daily SD × √252', '21 days'), 'volatility_63d': ('Daily SD × √252', '63 days'), 'volatility_252d': ('Daily SD × √252', '252 days'), 'volatility_ratio_21_252': ('21-day ÷ 252-day volatility', '21 / 252 days'),
               'drawdown_252d': ('Worst fall from a prior peak', '252 days'), 'beta_252d': ('Cov(industry, market) ÷ var(market), excess', '252 days'), 'market_momentum_3m': ('Compounded market return', '3 months'),
               'market_volatility_63d': ('Market daily SD × √252', '63 days'), 'market_breadth_3m': ('Share of industries with a positive return', '3 months'), 'smb_3m': ('Sum of small-minus-big returns', '3 months'), 'hml_3m': ('Sum of high-minus-low returns', '3 months'), 'industry': ('One-hot industry identity', '–')}
    tick = lambda v: '✓' if v else ''
    rows = [['Feature', 'Definition', 'Window', 'Offered: opp.', 'Offered: risk', 'LR uses', 'Risk uses']] + [[r.feature, windows[r.feature][0], windows[r.feature][1], tick(r.available_opportunity), tick(r.available_risk), tick(r.selected_opportunity), tick(r.selected_risk)] for r in features.itertuples()]
    table(s, .6, 1.55, [2.45, 4.0, 1.35, 1.15, 1.15, 1.0, 1.0], rows, .335, 12, 11, align=['l', 'l', 'l', 'c', 'c', 'c', 'c'])

    # A3
    s = slide('A3 · Targets and the purged time split', 'features/split_summary.csv; target_definitions.md.', 'Exact target definitions and row counts for every partition.')
    panel(s, .6, 1.6, 5.95, 1.75, 'Opportunity target', bullets(['1 if the industry’s compounded return over the next three calendar months exceeds the market’s; ties count as 0', 'Direct probability; the market itself is not forecast']), space=4)
    panel(s, 6.75, 1.6, 5.95, 1.75, 'Risk target', bullets(['Sample SD of daily returns over the same three months × √252', 'Uses actual trading days (59–65), not a fixed 63; models predict its logarithm']), space=4)
    sp = read('features/split_summary.csv')
    lab = {'train': 'Train', 'purged_boundary': 'Purged at boundaries', 'validation': 'Validation', 'historical_evaluation': 'Historical evaluation', 'excluded_after_cutoff': 'Excluded after cutoff'}
    rows = [['Monthly partition', 'Rows', 'Usable', 'Decision dates', 'First decision', 'Last decision', 'Outcomes end']] + [[lab[r.split], f'{r.rows:,}', f'{r.eligible_supervised:,}', r.decision_dates, r.first_decision[:7], r.last_decision[:7], r.last_target_end[:7]] for r in sp[sp.frequency.eq('monthly')].itertuples()]
    table(s, .6, 3.6, [3.0, 1.3, 1.3, 1.75, 1.6, 1.6, 1.55], rows, .4, 13)
    text(s, .6, 6.2, 12.1, .75, bullets(['Quarterly rows used for decisions: 3,871 train, 980 validation, 2,156 evaluation. Final fit uses 14,455 monthly rows (train plus validation).', 'Adjacent monthly outcomes overlap and industries share shocks, so rows are not independent.']), 14)

    # A4
    s = slide('A4 · Model specifications', 'opportunity/experiment_config.json; risk/selected_model_configs.json. Seed 42 throughout.', 'Grids were recorded before fitting; selection was locked before evaluation.')
    for i, (h, b) in enumerate([('Logistic regression', ['Standardized numbers, one-hot industry', 'Pure L2 penalty, lbfgs, up to 5,000 steps', 'Grid: C = 0.01, 0.1, 1, 10 × 3 feature groups', 'Chosen: group B (momentum + risk), C = 0.01', 'Decision rule: rank probabilities, take five']),
                                ('XGBoost', ['Shallow trees capture interactions', 'Grid: depth 2 or 3, 100 or 200 trees, rate 0.03 or 0.05', 'Fixed: child weight 10, subsample 0.8, columns 0.8, λ 5', 'Opportunity pick: group B, depth 3, 200 trees, 0.03', 'Risk pick: 3 volatilities, depth 2, 100 trees, 0.03']),
                                ('HAR-style regression', ['Log of 21-, 63- and 252-day volatility predicts log next-quarter volatility', 'OLS or Ridge with α = 0.1, 1, 10', 'Chosen: Ridge, α = 10', 'Forecasts are exponentiated without bias correction', 'An adaptation, not an exact HAR-RV replication'])]):
        panel(s, .6 + i * 4.1, 1.6, 3.9, 3.75, h, bullets(b), space=7, head_size=18)
    text(s, .6, 5.6, 12.1, 1.2, bullets(['36 opportunity and 20 fitted risk candidates, plus two persistence baselines', 'Opportunity selection: most top-five hits over 20 quarters, then lower log loss. Risk selection: lowest MAE, then RMSE.', 'Market context adds the same amount to every industry in a fixed LR, so it cannot directly reorder them within a date.']), 14, space=5)

    # A5
    ab = read('opportunity/ablation_best_candidates.csv')
    get = lambda fam, grp, col: ab[ab.model_family.eq(fam) & ab.feature_group.eq(grp)][col].iloc[0]
    s = slide('A5 · Validation: risk inputs helped, context did not', 'opportunity/ablation_best_candidates.csv. Best of each small grid on 20 validation quarters.', 'Best candidate per family and feature group. Differences of a few hits on 100 selections are within noise.')
    bar_chart(s, .6, 1.6, 7.2, 4.3, ['A: momentum + identity', 'B: add industry risk', 'C: add market context'], [('Logistic regression', [get('logistic_regression', k, P5N) for k in 'ABC']), ('XGBoost', [get('xgboost', k, P5N) for k in 'ABC'])], ['lr', 'xgb'], '0%', '0%', lo=0, hi=.75, gap=60, description='Validation top-five hit rate by feature group', size=12, label_size=13)
    rows = [['Family', 'Group', 'Hit rate', 'Log loss', 'Inputs']] + [[{'logistic_regression': 'LR', 'xgboost': 'XGBoost'}[f], k, pc(get(f, k, P5N), 0), num(get(f, k, 'log_loss'), 4), int(get(f, k, 'raw_feature_count'))] for f in ['logistic_regression', 'xgboost'] for k in 'ABC']
    table(s, 8.2, 1.65, [1.2, .8, .9, .9, .7], rows, .42, 14, 13, highlight=[2, 5])
    text(s, 8.2, 4.85, 4.5, 1.6, bullets(['100 selections per candidate: one hit is one point', 'A coin-flip log loss is 0.6931; only LR beats it, barely', 'Highlighted rows were refit and frozen']), 14, space=6)
    text(s, .6, 6.1, 7.2, .7, 'Top-five hit rate on 2010–2014 validation quarters. Random pick: ' + pc(base_val, 1), 14, 'market')

    # A6
    s = slide('A6 · Classification: discrimination and calibration', 'opportunity/classification_metrics.csv; evaluation_predictions.csv; calibration_bins.csv. Evaluation 2015–2025.', 'ROC curves hug the diagonal; calibration bins with few observations are noisy.')
    ser = []
    for m, c in [('logistic_regression', 'lr'), ('xgboost', 'xgb')]:
        q = ev_pred[ev_pred.model_id.eq(m)]
        fpr, tpr, _ = roc_curve(q.target_outperformance, q.predicted_probability)
        idx = np.linspace(0, len(fpr) - 1, 90).astype(int)
        ser.append(dict(name='LR' if c == 'lr' else 'XGBoost', points=[(round(a, 4), round(b, 4)) for a, b in zip(fpr[idx], tpr[idx])], color=c, line=2))
    ser.append(dict(name='Chance', points=[(0, 0), (1, 1)], color='market', line=1, dash=True))
    text(s, .6, 1.55, 4.1, .3, 'ROC curve', 14, 'deep', True)
    xy_chart(s, .6, 1.85, 4.1, 4.2, ser, 'False-positive rate', 'True-positive rate', (0, 1), (0, 1), '0.0', 'ROC curves for LR and XGBoost', legend=True, x_major=.2, y_major=.2)
    cb = read('opportunity/calibration_bins.csv').query("partition=='historical_evaluation'")
    ser = [dict(name='LR' if c == 'lr' else 'XGBoost', points=list(zip(q.mean_probability.round(3), q.actual_fraction_positive.round(3))), color=c, line=1.5, marker_size=7) for m, c in [('logistic_regression', 'lr'), ('xgboost', 'xgb')] for q in [cb[cb.model_id.eq(m)]]]
    ser.append(dict(name='Perfect', points=[(0, 0), (1, 1)], color='market', line=1, dash=True))
    text(s, 4.85, 1.55, 4.1, .3, 'Calibration', 14, 'deep', True)
    xy_chart(s, 4.85, 1.85, 4.1, 4.2, ser, 'Predicted probability', 'Share that outperformed', (0, 1), (0, 1), '0.0', 'Calibration curves for LR and XGBoost', legend=True, x_major=.2, y_major=.2)
    rows = [['Evaluation', 'LR', 'XGB']] + [[l, f(lrE[c]), f(xgE[c])] for l, c, f in [('Pooled AUC', 'roc_auc', num), ('Within-qtr AUC', 'mean_quarterly_roc_auc', num), ('Balanced acc.', 'balanced_accuracy', num), ('Precision', 'precision', num), ('Recall', 'recall', num), ('F1', 'f1', num), ('Log loss', 'log_loss', num), ('Brier', 'brier_score', num), ('Hit rate', P5N, num)]]
    table(s, 9.2, 1.65, [1.6, .95, .95], rows, .4, 13)
    text(s, .6, 6.2, 12.1, .7, bullets([f'Mean predicted probability 0.506 (LR) and 0.508 (XGBoost) against {base_ev:.3f} observed: both are overconfident.', 'Calibration bin counts vary widely; no recalibration was chosen after seeing these results.']), 14, space=3)

    # A7
    fi = read('opportunity/feature_importance.csv')
    num_c = fi[fi.kind.eq('logistic_numeric_coefficient') & fi.stage.eq('final_train_validation')].copy()
    num_c['n'] = num_c.feature.str.replace('numeric__', '')
    num_c = num_c.sort_values('importance', ascending=False)
    ind_c = fi[fi.kind.eq('logistic_industry_coefficient')].copy()
    ind_c['n'] = ind_c.feature.str.replace('industry__industry_', '')
    ind_c = ind_c.sort_values('importance')
    s = slide('A7 · What the logistic regression learned', 'opportunity/feature_importance.csv; robustness/logistic_feature_contributions.csv. Associations, not causes.', 'Coefficients are per one standard deviation of the input. Contributions plus the intercept sum exactly to the model score.')
    text(s, .6, 1.55, 4.0, .3, 'Coefficient per standard deviation', 14, 'deep', True)
    bar_chart(s, .6, 1.85, 4.0, 4.3, [{'momentum_12_1': '12–1 momentum', 'volatility_63d': '63-day volatility', 'momentum_1m': '1-month return', 'drawdown_252d': 'Drawdown', 'beta_252d': 'Beta', 'volatility_ratio_21_252': 'Volatility ratio', 'momentum_6m': '6-month return'}[n] for n in num_c.n], [('Coefficient', num_c.importance.round(4).tolist())], ['lr'], '0.00', '+0.00;−0.00', horizontal=True, gap=45, lo=-.14, hi=.18, description='LR numeric coefficients', size=11)
    ext = pd.concat([ind_c.tail(4).iloc[::-1], ind_c.head(4).iloc[::-1]])
    text(s, 4.75, 1.55, 3.8, .3, 'Strongest industry effects', 14, 'deep', True)
    signed_bars(s, 4.75, 1.85, 3.7, 4.3, [{'Measuring and Control Equipment': 'Measuring equip.', 'Electrical Equipment': 'Electrical equip.'}.get(DESC[n], DESC[n]) for n in ext.n], ext.importance.round(3).tolist(), number='0.00', label_number='+0.00;−0.00', horizontal=True, gap=45, lo=-.34, hi=.24, description='Largest and smallest LR industry coefficients', size=11)
    c0 = contrib[contrib.decision_date.eq('2014-12-31')]
    nm = {'numeric__volatility_63d': '63-day volatility', 'numeric__momentum_12_1': '12–1 momentum', 'numeric__momentum_6m': '6-month return', 'numeric__momentum_1m': '1-month return', 'numeric__beta_252d': 'Beta', 'numeric__volatility_ratio_21_252': 'Volatility ratio', 'numeric__drawdown_252d': 'Drawdown'}
    def term(i, f):
        return c0[c0.industry.eq(i) & c0.feature.eq(f)].contribution.iloc[0]
    rows = [['Dec 2014 score', 'Ships', 'Retail']] + [[l, num(term('Ships', f), 3, True), num(term('Rtail', f), 3, True)] for f, l in nm.items()]
    rows += [['Industry', num(term('Ships', 'industry__industry_Ships'), 3, True), num(term('Rtail', 'industry__industry_Rtail'), 3, True)], ['Intercept', num(term('Ships', 'intercept'), 3, True), num(term('Rtail', 'intercept'), 3, True)],
             ['Total (logit)', num(c0[c0.industry.eq('Ships')].contribution.sum(), 3, True), num(c0[c0.industry.eq('Rtail')].contribution.sum(), 3, True)]]
    table(s, 8.75, 1.65, [1.95, 1.0, 1.0], rows, .39, 13, bold_rows=[len(rows) - 1], highlight=[len(rows) - 1])
    text(s, .6, 6.25, 12.1, .65, bullets(['Positive means a higher probability of beating the market, holding the other inputs fixed.', 'Industry identity is 79% of XGBoost’s total gain, so both models partly learn fixed industry tilts.']), 14, space=3)

    # A8
    s = slide('A8 · Risk forecasts: full metrics and stress behavior', 'risk/regression_metrics.csv; stress_period_metrics.csv. Errors in percentage points of annualized volatility.', 'HAR slightly beats XGBoost in evaluation, but the validation winner stays preferred. Long-term persistence has the best QLIKE.')
    order = [('persistence_63d', 'Recent persistence'), ('persistence_252d', 'Long-term persistence'), ('har_ridge_10', 'HAR Ridge'), (XR, 'XGBoost (chosen)')]
    rows = [['Approach', 'Validation MAE', 'Evaluation MAE', 'Evaluation RMSE', 'R²', 'Rank corr.', 'QLIKE']] + [[l, num(risk_val.loc[m, 'mae_percentage_points'], 2), num(risk.loc[m, 'mae_percentage_points'], 2), num(risk.loc[m, 'rmse_percentage_points'], 2), num(risk.loc[m, 'r_squared']), num(risk.loc[m, 'mean_quarterly_spearman']), num(risk.loc[m, 'qlike'])] for m, l in order]
    table(s, .6, 1.6, [2.8, 1.65, 1.65, 1.75, 1.3, 1.5, 1.45], rows, .42, 14, 13, highlight=[4])
    text(s, .6, 3.9, 7, .3, 'Average error by period', 14, 'deep', True)
    per = ['Remaining quarters', '2022 decline', 'COVID 2020Q1']
    bar_chart(s, .6, 4.2, 7.0, 2.65, ['Normal quarters (39)', '2022 (4 quarters)', 'COVID (1 quarter)'], [(l, [stress_risk.loc[(m, p), 'mae_percentage_points'] for p in per]) for m, l in [('persistence_63d', 'Recent persistence'), ('har_ridge_10', 'HAR Ridge'), (XR, 'XGBoost')]], ['hair', 'market', 'risk'], '0', '0.0', lo=0, hi=60, gap=60, description='Mean absolute error by period', size=12)
    panel(s, 7.95, 4.0, 4.75, 2.85, 'Reading this', bullets(['Every approach under-forecast all 49 industries in COVID', 'Five lowest forecasts realized 15.6% volatility; five highest realized 38.2%', 'On average 3.7 of the five riskiest and 2.5 of the five calmest were named correctly', 'Persistence already ranks well (0.80)']), space=5)

    # A9
    cost = read('robustness/transaction_cost_sensitivity.csv')
    s = slide('A9 · Portfolio accounting and trading costs', 'src/backtest.py; robustness/transaction_cost_sensitivity.csv.', 'Costs are illustrative. The market benchmark is uncharged.')
    panel(s, .6, 1.6, 5.6, 5.2, 'How returns are computed', bullets(['Each quarter starts with five positions of 20%', 'Positions compound monthly; weights drift with no monthly rebalancing', 'One-way turnover = half the sum of absolute weight changes, including cash', 'Starting from cash counts as 100% turnover', 'Net first month = (1 − cost × turnover)(1 + gross) − 1', 'CAGR compounds wealth; Sharpe uses monthly excess returns × √12', 'Drawdown starts from initial wealth and uses month ends', 'No taxes, market impact, liquidity or execution delay']), size=15, space=8)
    text(s, 6.55, 1.6, 6, .3, 'Growth a year as trading costs rise', 14, 'deep', True)
    bps = [0, 10, 25, 50, 100]
    xy_chart(s, 6.55, 1.9, 6.15, 4.0, [dict(name=NAMES[k], points=[(b, round(cost[cost.strategy.eq(k) & cost.cost_bps.eq(b)].cagr.iloc[0] * 100, 2)) for b in bps], color=c, line=2.25, marker_size=6) for k, c in [('B', 'lr'), ('A', 'mom'), ('market', 'ink'), ('F', 'risk')]], 'Cost, basis points of one-way turnover', 'Growth (% a year)', (0, 100), (6, 18), description='CAGR by cost rate for four portfolios', size=11, legend=True, x_major=25, y_major=2)
    at = lambda k, b: pc(cost[cost.strategy.eq(k) & cost.cost_bps.eq(b)].cagr.iloc[0], 1)
    text(s, 6.55, 6.05, 6.15, .8, bullets([f'At 100 bps: LR {at("B", 100)}, momentum {at("A", 100)}, F {at("F", 100)}, market {at("market", 100)}', 'LR stays above the uncharged market at each rate, before uncertainty']), 14, space=4)

    # A10
    ks = ['A', 'B', 'C', 'D', 'E', 'F', 'xgboost', 'momentum_12_1', 'risk_adjusted_momentum', 'equal_weight', 'market']
    s = slide('A10 · Every strategy, gross and net', 'final/final_strategy_performance.csv. January 2015–December 2025. 12–1 and risk-adjusted momentum were added after evaluation and are exploratory.', 'All eleven portfolios at zero, ten and twenty-five basis points.')
    n10 = perf_all[perf_all.cost_bps.eq(10)].set_index('strategy')
    rows = [['Strategy', 'Growth', 'Net 10', 'Net 25', 'Volatility', 'Sharpe', 'Sharpe net 25', 'Sortino', 'Worst fall', 'Hit rate', 'Turnover', '$100 grew to']]
    for k in ks:
        r = gross.loc[k]
        rows.append([(k + '  ' if len(k) == 1 else '') + NAMES[k].replace('historical', 'past'), pc(r.cagr), pc(n10.loc[k].cagr), pc(net25.loc[k].cagr), pc(r.annualized_volatility), num(r.sharpe_ratio), num(net25.loc[k].sharpe_ratio), num(r.sortino_ratio), pc(r.maximum_drawdown, 1), '' if pd.isna(r.precision_at_5) else pc(r.precision_at_5, 1), '' if pd.isna(r.average_quarterly_turnover) else pc(r.average_quarterly_turnover, 0), f'${r.final_wealth_100:.0f}'])
    table(s, .6, 1.6, [2.6, .85, .8, .8, .9, .8, .95, .8, .9, .8, .9, 1.0], rows, .41, 12, 11, highlight=[2, 6, 11])

    # A11
    s = slide('A11 · Wealth and drawdowns', 'risk_aware/monthly_portfolio_returns.csv. Gross, month-end observations.', 'LR ends highest. F has the lowest final wealth of the four lines.')
    ks4 = [('B', 'lr', 'LR'), ('A', 'mom', 'Momentum'), ('market', 'ink', 'Market'), ('F', 'risk', 'F')]
    ks3 = [q for q in ks4 if q[0] != 'A']
    text(s, .6, 1.55, 6, .3, 'Growth of $100', 14, 'deep', True)
    line_chart(s, .6, 1.85, 6.0, 4.9, DATES, [(NAMES[k], wealth(k)) for k, _, _ in ks4], [c for _, c, _ in ks4], '$0', dates=True, lo=50, hi=550, major=100, right=.23, end_labels=[[f'{l} ${wealth(k)[-1]:.0f}', ' '] if k == 'A' else [' ', f'{l} ${wealth(k)[-1]:.0f}'] if k == 'market' else f'{l} ${wealth(k)[-1]:.0f}' for k, _, l in ks4], description='Growth of 100 dollars for four portfolios')
    text(s, 6.8, 1.55, 6, .3, 'Fall from the previous peak', 14, 'deep', True)
    dd = lambda k: (np.array(wealth(k)) / np.maximum.accumulate(wealth(k)) - 1).round(4).tolist()
    line_chart(s, 6.8, 1.85, 5.9, 4.9, DATES, [(NAMES[k], dd(k)) for k, _, _ in ks3], [c for _, c, _ in ks3], '0%', dates=True, lo=-.3, hi=0, major=.05, right=.03, legend=True, description='Drawdowns for LR, the market and F', width=1.75)

    # A12
    sub_p = read('robustness/subperiod_performance.csv').query('cost_bps==0').set_index(['period', 'strategy'])
    st = read('risk_aware/stress_period_results.csv').set_index(['strategy', 'period'])
    mkc = {}
    for p in ['2015-2019', '2020-2021', '2022-2025']:
        mkc[p] = sub_p.loc[(p, 'market'), 'cagr']
    s = slide('A12 · Results change with the period', 'robustness/subperiod_performance.csv; risk_aware/stress_period_results.csv. Gross. Short windows are descriptive.', 'No strategy leads in every window.')
    text(s, .6, 1.55, 7, .3, 'Growth a year by subperiod', 14, 'deep', True)
    ps = ['2015-2019', '2020-2021', '2022-2025']
    bar_chart(s, .6, 1.85, 7.4, 4.2, [p.replace('-', '–') for p in ps], [(l, [sub_p.loc[(p, k), 'cagr'] for p in ps]) for k, l in [('B', 'LR'), ('A', 'Momentum'), ('F', 'LR + forecast risk'), ('market', 'Market')]], ['lr', 'mom', 'risk', 'ink'], '0%', '0.0%', lo=0, hi=.52, gap=50, description='CAGR by subperiod', size=12)
    rows = [['Stress return', '2020 Q1', 'Year 2022']] + [[l, pc(st.loc[(k, '2020Q1'), 'gross_return'], 1, True), pc(st.loc[(k, '2022'), 'gross_return'], 1, True)] for k, l in [('A', 'A  Momentum'), ('B', 'B  LR'), ('C', 'C  Mom. + past risk'), ('D', 'D  LR + past risk'), ('E', 'E  Mom. + forecast'), ('F', 'F  LR + forecast'), ('market', 'Market')]]
    table(s, 8.35, 1.65, [1.95, 1.3, 1.1], rows, .42, 13, 12, highlight=[7])
    text(s, 8.35, 5.2, 4.35, 1.6, bullets(['Low-risk selection softened COVID but did not avoid it', '2022 favored LR’s coal, oil and defense picks', f'In 2015–2019, F grew {pc(sub_p.loc[("2015-2019", "F"), "cagr"], 1)} with a 1.05 Sharpe']), 14, space=5)
    text(s, .6, 6.2, 7.4, .6, 'Momentum’s 2020–2021 surge and LR’s 2022 gain dominate their full-period results.', 14, 'market')

    # A13
    s = slide('A13 · Which differences stand clear of zero?', 'robustness/bootstrap_confidence_intervals.csv; diagnostic_market_benchmark/bootstrap_intervals.csv. Gross, four-quarter blocks, 10,000 draws, seed 42.', 'Only volatility differences have intervals that exclude zero.')
    def rows_for(metric, sc):
        out = [('LR − market', *[v * sc for v in interval(mk_int, cost_bps=0, block_quarters=4, metric=metric)], 'lr')]
        for l, c, col in [('LR − momentum', 'B-A', 'mom'), ('F − LR', 'F-B', 'risk'), ('F − D', 'F-D', 'risk'), ('E − C', 'E-C', 'xgb')]:
            out.append((l, *[v * sc for v in interval(boot, comparison=c, cost_bps=0, block_quarters=4, metric=metric)], col))
        return out
    for i, (h, m, sc, lo2, hi2, tk, u) in enumerate([('Growth a year (pp)', 'cagr', 100, -16, 16, [-10, 0, 10], 'pp'), ('Volatility (pp)', 'annualized_volatility', 100, -10, 6, [-8, -4, 0, 4], 'pp')]):
        x = .6 + i * 6.2
        text(s, x, 1.55, 5.8, .3, h, 14, 'deep', True)
        forest(s, x, 1.9, 5.9, rows_for(m, sc), lo2, hi2, tk, u, label_w=1.55, value_w=1.8, row_h=.53)
    rows = [['Sharpe difference', 'Estimate', '95% interval', 'Includes zero?']]
    for l, e, a, b, _ in rows_for('sharpe_ratio', 1):
        rows.append([l, num(e, 3, True), f'{num(a, 3, True)} to {num(b, 3, True)}', 'yes' if a <= 0 <= b else 'no'])
    table(s, .6, 5.0, [1.9, 1.1, 2.0, 1.5], rows, .315, 13, 12)
    text(s, 7.4, 5.0, 5.3, 1.8, bullets(['D and F use the LR signal with past and forecast risk; C and E use momentum', 'Draws keep each quarter’s three months together and pair every strategy', 'Intervals are conditional on the chosen strategies and ignore selection uncertainty']), 14, space=4)

    # A14
    s = slide('A14 · LR against the market, leaving out one year', 'diagnostic_market_benchmark/leave_one_year_out.csv; bootstrap_intervals.csv. Exploratory, designed after seeing the results.', 'Every year is dropped in turn, not just the one that prompted the check.')
    ly = loyo.drop('none')
    v = (ly.cagr_difference * 100).round(2).tolist()
    text(s, .6, 1.55, 7, .3, 'LR minus market growth (pp a year) when the labeled year is excluded', 14, 'deep', True)
    signed_bars(s, .6, 1.85, 6.6, 4.1, ly.index.astype(str).tolist(), v, number='0', label_number='+0.0;−0.0', lo=-2, hi=6.5, gap=35, description='Growth difference with each year excluded', size=12, label_size=12)
    lbl = {'cagr': 'Growth (pp)', 'annualized_volatility': 'Volatility (pp)', 'sharpe_ratio': 'Sharpe', 'mean_quarterly_return': 'Per quarter (pp)', 'annualized_alpha': 'Alpha (pp)', 'beta': 'Beta'}
    rows = [['LR − market', 'Gross', '95% interval', 'Net 25']]
    for m, l in lbl.items():
        sc = 100 if '(pp)' in l else 1
        e, a, b = interval(mk_int, cost_bps=0, block_quarters=4, metric=m)
        e2 = interval(mk_int, cost_bps=25, block_quarters=4, metric=m)[0]
        dg = 2 if sc == 100 else 3
        sg = m != 'beta'
        rows.append([l, num(e * sc, dg, sg), f'{num(a * sc, dg, sg)} to {num(b * sc, dg, sg)}', num(e2 * sc, dg, sg)])
    table(s, 7.5, 1.65, [1.6, .95, 1.75, .95], rows, .42, 13, 12)
    text(s, 7.5, 4.8, 5.2, 2.0, bullets([f'Full period: LR {pc(loyo.loc["none", "lr_cagr"])}, market {pc(loyo.loc["none", "market_cagr"])}', f'Without 2022: LR {pc(loyo.loc["2022", "lr_cagr"])}, market {pc(loyo.loc["2022", "market_cagr"])}', f'Sharpe also falls below the market without 2025 ({num(loyo.loc["2025", "lr_sharpe_ratio"])} against {num(loyo.loc["2025", "market_sharpe_ratio"])})', 'Dropping the best year always hurts; the point is how much depends on it']), 14, space=5)
    text(s, .6, 6.1, 6.6, .7, 'Beta is compared with one; the other rows are compared with zero. Two- and eight-quarter blocks give the same conclusions for growth, Sharpe and alpha.', 13, 'market')

    # A15
    lv = read('diagnostic_low_volatility/comparison.csv')
    ov = read('diagnostic_low_volatility/shortlist_overlap_summary.csv').set_index(['strategy', 'comparison'])
    s = slide('A15 · Is strategy F just low-volatility investing?', 'diagnostic_low_volatility. Exploratory, added after evaluation. Gross unless stated, January 2015–December 2025.', 'F shares two thirds of its holdings with a pure low-forecast-volatility rule, but the opportunity signal changes one or two names a quarter.')
    rows = [['Strategy', 'Growth', 'Net 25 bps', 'Volatility', 'Sharpe', 'Worst fall', 'Turnover', 'Hit rate']] + [[{'low_vol_historical': 'Past risk only', 'low_vol_predicted': 'Forecast risk only'}.get(r.strategy, r.strategy + '  ' + r.label.replace('historical', 'past')), pc(r.gross_cagr), pc(r.net_cagr_25bps), pc(r.annualized_volatility), num(r.gross_sharpe), pc(r.maximum_drawdown, 1), pc(r.average_turnover, 0), pc(r.precision_at_5, 1)] for r in lv.itertuples()]
    table(s, .6, 1.6, [3.1, 1.25, 1.35, 1.35, 1.2, 1.35, 1.25, 1.25], rows, .42, 14, 13, highlight=[1, 2])
    f1, f2 = ov.loc[('low_vol_predicted', 'F')], ov.loc[('low_vol_historical', 'F')]
    for i, (n, l) in enumerate([(f'{f1.mean_common_holdings:.2f} of 5', 'holdings F shares with forecast-risk-only, on average'), (f'{f2.mean_common_holdings:.2f} of 5', 'holdings F shares with past-risk-only'), (f'{int(f1.identical_quarters)} of 44', 'quarters with an identical forecast-only shortlist')]):
        card(s, .6 + i * 4.1, 4.8, 3.9, .95)
        text(s, .8 + i * 4.1, 4.8, 1.55, .95, n, 20, 'risk', True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 2.4 + i * 4.1, 4.8, 2.0, .95, l, 12, anchor=MSO_ANCHOR.MIDDLE)
    text(s, .6, 5.95, 12.1, .95, bullets(['Adding an opportunity signal raised growth and Sharpe over the matching risk-only rule, most for LR (D and F).', 'Forecast-only had lower volatility and turnover than past-only, but lower growth and Sharpe. With 44 dependent quarters, none of this establishes skill.']), 14, space=4)

    # A16
    s = slide('A16 · Two more decisions: before COVID and 2022', 'worked_shortlist_comparison.csv; quarterly_portfolio_returns.csv. Dates were fixed in advance of the Task 6 evaluation.', 'December 2019 preceded COVID; December 2021 preceded the 2022 decline.')
    for r, (dt, ttl) in enumerate([('2019-12-31', '31 December 2019, outcome 2020 Q1'), ('2021-12-31', '31 December 2021, outcome 2022 Q1')]):
        y = 1.55 + r * 2.7
        text(s, .6, y, 8, .3, ttl, 15, 'deep', True)
        rows = [['Strategy', 'Five picks in rank order', 'Return', 'Market']]
        for k in ['A', 'B', 'F']:
            rows.append([k + '  ' + NAMES[k], ', '.join(DESC[n] for n in picks(dt, k)), pc(qret(dt, k), 1, True), pc(qret(dt, 'market'), 1, True)])
        table(s, .6, y + .35, [2.2, 7.7, 1.1, 1.1], rows, .46, 13, 12, align=['l', 'l', 'r', 'r'], wrap_h=[.36, .55, .55, .55])

    # A17
    s = slide('A17 · Limitations and proposed next steps', 'limitations.md; research_findings.md. Next steps are proposals; none has been run.', 'Limits are disclosed throughout; next steps are ordered by how much they would strengthen the evidence.')
    panel(s, .6, 1.6, 5.95, 5.2, 'Limitations', bullets(['The five-industry mandate is assumed', 'Research portfolios are not tradable; data are a revised vintage', 'Publication timing of past data is unverified', 'Monthly outcomes overlap; industries share shocks', 'Only 20 validation and 44 evaluation quarters', '2015–2025 was viewed for baselines: not a pristine holdout', 'Yes/no labels ignore how big a win or loss is', 'Fixed models do not adapt; forecasts miss shocks', 'Percentile scores ignore magnitudes and correlations', 'Costs are illustrative; taxes and impact are excluded']), size=15, space=5)
    panel(s, 6.75, 1.6, 5.95, 5.2, 'Proposed next steps, in order', [dict(runs=[(f'{i}. ', {'b': True, 'color': 'lr'}), (t, {})], space=9) for i, t in enumerate(['One pre-registered test of the frozen model on 1970–1989, unused in modeling so far', 'Treat 2026 Q1–Q3 as a small forward check', 'Predict return size or rank, and select on rank correlation rather than hit rate', 'Retrain through time; test dropping industry identity; add book-to-market and size inputs already in the source file', 'Hold 10–15 industries, or tilt from market weights, to cut the 11.3% tracking error', 'Use risk forecasts to size positions or target volatility'], 1)], size=15)

    # A18
    s = slide('A18 · Sources, reproducibility and verification', 'data_sources.md; verified_references.csv; README.md; test_execution.log.', 'Everything in the deck is read from saved result files by the build script.')
    panel(s, .6, 1.6, 5.95, 2.9, 'Data', bullets(['Kenneth French Data Library: 49 industries and research factors, daily and monthly', 'September 2026 CRSP vintage, downloaded 25 November 2026, SHA-256 recorded', 'Copyright Fama and French; no redistribution license was established']), space=7)
    panel(s, 6.75, 1.6, 5.95, 2.9, 'Reproduce', bullets(['Python 3.14.3 with pinned packages', 'reproduce_project.py: frozen or full rebuild in an isolated folder', '124 automated tests pass', 'Frozen models and inputs are checksum-verified before evaluation']), space=7)
    panel(s, .6, 4.7, 12.1, 2.15, 'Key references', bullets(['Fama and French (1993), Common risk factors in the returns on stocks and bonds · Jegadeesh and Titman (1993), Returns to buying winners and selling losers', 'Corsi (2009), A simple approximate long-memory model of realized volatility · Chen and Guestrin (2016), XGBoost', 'Künsch (1989), The jackknife and the bootstrap for general stationary observations · IMF Global Financial Stability Report, October 2024, chapter 3']), space=5)


P5N = 'mean_quarterly_precision_at_5'
lrE, xgE = clf.loc[('historical_evaluation', 'logistic_regression')], clf.loc[('historical_evaluation', 'xgboost')]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_slides()
    split = len(prs.slides)
    appendix()
    add_sections(prs, [('Talk', 0, split - 1), ('Appendix', split, len(prs.slides) - 1)])
    prs.core_properties.title = 'Can machine learning choose 5 of 49 industries?'
    prs.core_properties.author = ''
    target = OUT / f'{NAME}.pptx'
    prs.save(target)
    total = sum(n[2] or 0 for n in NOTES)
    lines = ['# Speaker notes', '', f'Talk: {split} slides, {total} seconds ({total / 60:.0f} minutes). Speakers are not assigned; divide the slides among your team.', '']
    for i, (t, n, sec) in enumerate(NOTES, 1):
        lines += [f'## Slide {i}: {t}', ''] + ([f'Suggested time: {sec} seconds.', ''] if sec else []) + [n, '']
    (OUT / 'speaker_notes.md').write_text('\n'.join(lines))
    print(f'{len(prs.slides)} slides ({split} talk), {total} s')


if __name__ == '__main__':
    main()
