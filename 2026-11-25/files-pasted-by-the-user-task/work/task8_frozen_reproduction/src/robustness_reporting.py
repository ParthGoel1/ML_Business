"""Readable diagnostics, figures and notebook for Task 7."""
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf
from robustness_analysis import ROOT,OUT
from risk_reporting import table


def main():
    def read(name):return pd.read_csv(OUT/f'{name}.csv')
    paired=read('paired_strategy_comparisons');ci=read('bootstrap_confidence_intervals');sub=read('subperiod_performance')
    additional=read('additional_baseline_performance');attr=read('industry_attribution_summary');cost=read('transaction_cost_sensitivity')
    diffs=read('quarterly_return_differences');cutoff=read('logistic_cutoff_examples');overlap=read('shortlist_overlap')
    primary=ci.query('block_quarters==4 and cost_bps==0')
    charts=OUT/'charts';charts.mkdir(exist_ok=True)
    def save(fig,name):fig.tight_layout();fig.savefig(charts/name,dpi=150,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for (name,g),ax in zip(diffs.query('cost_bps==0').groupby('comparison'),axes.flat):
        ax.hist(g.return_difference*100,bins=12);ax.axvline(0,color='black',linestyle='--');ax.set(title=name,xlabel='Quarterly return difference (pp)',ylabel='Quarters')
    save(fig,'01_paired_distributions.png')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for metric,ax in zip(['cagr','sharpe_ratio'],axes):
        g=primary[primary.metric==metric];factor=100 if metric=='cagr' else 1
        # Interval and point are separate: percentile interval need not bracket sample estimate.
        for i,row in enumerate(g.itertuples()):
            ax.plot([row.lower_95*factor,row.upper_95*factor],[i,i],linewidth=3)
            ax.scatter(row.estimate*factor,i,color='black',zorder=3)
        ax.set_yticks(range(len(g)),g.comparison);ax.axvline(0,color='grey',linestyle='--')
        ax.set(title='Conditional 95% bootstrap intervals',xlabel='CAGR difference (pp)' if metric=='cagr' else 'Sharpe difference')
    save(fig,'02_bootstrap_intervals.png')
    fig,ax=plt.subplots(figsize=(12,5));sub.query("cost_bps==0 and strategy in ['A','B','F','momentum_12_1','risk_adjusted_momentum']").pivot(index='period',columns='strategy',values='cagr').mul(100).plot.bar(ax=ax,rot=0)
    ax.set(title='Fixed subperiods · gross CAGR',ylabel='CAGR (%)',xlabel='');save(fig,'03_subperiods.png')
    fig,ax=plt.subplots(figsize=(11,7));g=pd.concat([attr.head(8),attr.tail(8)]).sort_values('B_minus_A_arithmetic_contribution')
    ax.barh(g.industry,g.B_minus_A_arithmetic_contribution*100);ax.axvline(0,color='grey');ax.set(title='Industry contributions to B minus A',xlabel='Sum of arithmetic quarterly return differences (pp)');save(fig,'04_attribution.png')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for strategy,g in cost.groupby('strategy'):
        axes[0].plot(g.cost_bps,g.cagr*100,label=strategy);axes[1].plot(g.cost_bps,g.sharpe_ratio,label=strategy)
    axes[0].set(title='Illustrative cost sensitivity',xlabel='Basis points per one-way turnover',ylabel='Net CAGR (%)')
    axes[1].set(title='Illustrative cost sensitivity',xlabel='Basis points per one-way turnover',ylabel='Net monthly Sharpe');axes[1].legend(ncol=2,fontsize=8);save(fig,'05_cost_sensitivity.png')
    contribution=read('logistic_feature_contributions')
    visible=contribution.merge(cutoff[['decision_date','industry','rank']],on=['decision_date','industry'],how='inner',validate='many_to_one')
    visible.to_csv(OUT/'logistic_cutoff_contributions.csv',index=False)
    fig,axes=plt.subplots(3,1,figsize=(12,12))
    for (date,g),ax in zip(visible.groupby('decision_date'),axes):
        numerical=g[g.feature.str.startswith('numeric__')].pivot(index='industry',columns='feature',values='contribution')
        numerical.plot.bar(ax=ax,rot=0);ax.set(title=f'{date}: LR ranks 4–7 · numerical logit terms',ylabel='Logit contribution',xlabel='');ax.legend(fontsize=7,ncol=3)
    save(fig,'06_logit_cutoffs.png')
    topquarters=diffs.query("comparison=='B-A' and cost_bps==0").sort_values('return_difference')
    topquarters=pd.concat([topquarters.head(5),topquarters.tail(5)])
    topquarters.to_csv(OUT/'extreme_contributing_quarters.csv',index=False)
    lines=['# Task 7: robustness, attribution and explainability',
      'Diagnostic only. Frozen LR, frozen XGBoost risk model, lambda=0.75 and all existing experiments remain unchanged. Two additional simple benchmarks were proposed after historical inspection and are explicitly exploratory.',
      '## Concise cross-task findings',
      'Tasks 1–3 established the revised French research data, financial baselines, leakage-controlled features and outcome-based partitions. Task 4 selected LR by validation; historical outperformance classification was weak despite stronger realized portfolio wealth. Task 5 improved volatility MAE and cross-sectional risk ranking, but all forecasts severely underestimated COVID volatility. Task 6 reduced portfolio risk and turnover with forecast-risk ranking while sacrificing return. Task 7 finds wide conditional uncertainty and nonuniform subperiod advantages, limiting claims of reliable ML superiority.',
      '## Exploratory simple benchmarks',table(additional.query('cost_bps in [0,25]')[['strategy','cost_bps','cagr','annualized_volatility','sharpe_ratio','maximum_drawdown','final_wealth_100']]),
      '12–1 momentum improves gross CAGR over six-month momentum (14.17% versus 13.62%), but remains below LR (16.35%). Risk-adjusted six-month momentum yields 10.27%. These rules do not reproduce the full LR result here; the 12–1 result shows some improvement is achievable by a simple alternative. This is not independent confirmatory evidence and no benchmark was tuned.',
      '## Paired comparisons: gross and 25-bps net',table(paired),
      'Quarterly distributions are saved in quarterly_return_differences.csv. Dates in best/worst columns are decision dates; outcomes occur over the following three months.',
      '## Conditional moving-block uncertainty',table(ci),
      'Seed 42; 10,000 paired replications for overlapping noncircular blocks of four quarters, with two/eight-quarter sensitivity. Draw block starts uniformly from the valid consecutive blocks, concatenate, and trim to 44 quarters. All three months stay together. The same quarter indices sample every strategy, market, RF and complete-quarter hit counts. Monthly-frequency CAGR, sample-volatility and excess-return Sharpe are recomputed on each sample. Precision@5 samples quarter hit fractions, never independent industries. Realized net returns and costs are resampled without inventing trades at bootstrap block joins.',
      'Intervals are 2.5th/97.5th percentiles conditional on fixed fitted strategies and the observed sample; they do not encompass all selection uncertainty, revisions or future regimes. Noncircular block sampling also weights boundary quarters differently from interior quarters. Only 44 quarters and multiple comparisons preclude strong significance claims. A bootstrap interval excluding zero is not a comprehensive proof of superiority.',
      'For B−A gross CAGR, the point difference is +2.73 pp and primary interval −7.67 to +11.12 pp; Sharpe difference +0.181 has interval −0.133 to +0.528. The Precision@5 difference +2.27 pp has interval −7.27 to +11.36 pp. F−D portfolio volatility difference −0.94 pp has a primary interval entirely below zero, but its CAGR and Sharpe differences span zero. Forecast risk can have risk-reduction value without demonstrated superior returns.',
      '## Subperiod persistence',table(sub.query("strategy in ['A','B','F','momentum_12_1','risk_adjusted_momentum'] and cost_bps==0")),
      'LR beats momentum in 2015–2019 (11.12% versus 7.15% CAGR) and 2022–2025 (18.75% versus 8.15%), but trails in 2020–2021 (25.32% versus 45.22%). Its advantage is not uniform. Subperiods retain realized continuous evaluation turnover/costs rather than starting from cash again. Wealth is rebased for descriptive metrics; initial wealth is included in each subperiod drawdown. Short windows are unstable. calendar_year_returns.csv and quarterly_performance.csv provide full timing detail.',
      '## Industry and quarter attribution',table(attr),table(topquarters),table(read('selected_rejected_outcomes')),
      'Each selected-industry quarterly contribution is 0.20×its compounded three-month return. Contributions reconcile to gross portfolio quarter returns. B−A arithmetic contributions sum across quarters; they do not sum to compounded wealth advantage. Guns, Chips, Clths, MedEq and Steel are the leading positive arithmetic contributors. Shared names cancel when both hold them at the same initial weight. Selection frequencies and negative contributors are reported explicitly. Outperformance/underperformance refers to market-relative outcomes, so an outperforming industry can still lose money; mean absolute returns and market excess are reported separately. Contributions are observational, not causal.',
      '## Shortlist differences',table(overlap),table(cutoff[['decision_date','industry','rank','predicted_probability','logit','selected']]),
      'A ranks historical compounded six-month momentum; B ranks the frozen LR probability; F gives 75% weight to forecast-risk attractiveness percentile and 25% to LR opportunity percentile. The three example decisions retain all 49 candidates for A/B/F in shortlist_explanations.csv. Outcomes are deliberately separate in shortlist_outcomes.csv. LR cutoff examples include ranks 4–7, covering selected and rejected candidates.',
      'The logit decomposition uses the fitted numerical scaler, industry encoder and coefficients: transformed_feature×coefficient, plus intercept. Every contribution sum matches decision_function within 1e−12. All 147 example industry-date pairs and all encoded terms are saved. Zero dummy terms remain explicit. These terms explain the fitted score, not causal economic drivers. Numerical terms for ranks 4–7 are plotted; categorical terms and intercept must also be included for the complete decision.',
      '## Cost robustness',table(cost[['strategy','cost_bps','cagr','sharpe_ratio']]),
      'Costs of 0/10/25/50/100 bps apply to existing one-way turnover, with initial cash formation charged and market uncharged. Fees multiply first-month wealth; later months in each quarter have no additional rebalance fee. Existing 0/10/25-bps returns reconcile. This sensitivity is descriptive and does not select a strategy.',
      '## What is justified and what remains unproven',
      'LR has higher realized full-period wealth than momentum, but its advantage is not persistent across every subperiod and conditional intervals are wide. Simple 12–1 momentum achieves some improvement, while the tested risk-adjusted momentum rule underperforms. Better volatility forecasts can support lower-risk and lower-turnover shortlists, but did not establish improved investment returns. Drivers are concentrated in specific industries and quarters and may not recur. No statistical significance, causal relationship or future-performance guarantee is established. Publication timing, revised research portfolios, illustrative costs, overlapping training outcomes, validation selection and prior historical inspection remain limitations. No retraining, new predictive feature, macro data or optimizer was introduced.']
    (OUT/'robustness_summary.md').write_text('\n\n'.join(lines)+'\n')
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s))
    def code(s):cells.append(nbf.v4.new_code_cell(s))
    md('# Task 7 — Robustness, attribution and decision explainability\n\nDiagnostic analysis of fixed fitted strategies. The two additional simple rules are exploratory because they were proposed after seeing historical results. No model or lambda is selected again.')
    code("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display,Image,Markdown\nROOT=Path.cwd() if (Path.cwd()/'src').exists() else Path.cwd().parent\nOUT=ROOT/'results/robustness'\ndef show(name): display(pd.read_csv(OUT/(name+'.csv')))\ndef chart(name): display(Image(filename=str(OUT/'charts'/name),width=1050))")
    md('## Additional fixed financial rules\n\nTop-five 12–1 momentum and six-month momentum divided by historical 63-day annualized volatility use existing features. Invalid or nonpositive denominators raise errors. Identifiers break ties. The existing equal-weight quarterly engine and costs are reused.')
    code("show('additional_baseline_performance')")
    md('## Paired comparisons\n\nAll comparisons use common dates and the same cash-start convention. Quarterly differences, median, win fraction and best/worst contributions complement CAGR and monthly risk metrics.')
    code("show('paired_strategy_comparisons')\nchart('01_paired_distributions.png')")
    md('## Paired moving-block bootstrap\n\nSeed 42, 10,000 replications, primary four-quarter blocks and two/eight-quarter sensitivity. Noncircular overlapping blocks are concatenated and truncated to 44 quarters. Strategy/market/RF returns and quarter hit counts share indices. Three months within a quarter remain intact; monthly metrics are recomputed. Costs are resampled as realized rather than recalculated as hypothetical block-join trades. These conditional intervals exclude much selection uncertainty; 44 quarters and multiple comparisons limit inference.')
    code("show('bootstrap_confidence_intervals')\nchart('02_bootstrap_intervals.png')")
    md('## Fixed subperiods and calendar years\n\n2015–2019, 2020–2021 and 2022–2025 are descriptive, potentially unstable windows. Existing costs/turnover continue across their boundaries; no new cash formation is inserted.')
    code("show('subperiod_performance')\nshow('calendar_year_returns')\nchart('03_subperiods.png')")
    md('## Arithmetic return attribution\n\nMultiply each selected industry’s realized quarter return by 20%; contributions sum to gross portfolio return. Summing B−A across quarters is arithmetic attribution, not compounded-wealth attribution. Market outperformance is not necessarily an absolute gain.')
    code("show('industry_attribution_summary')\nshow('selected_rejected_outcomes')\nshow('extreme_contributing_quarters')\nchart('04_attribution.png')")
    md('## Three historical decision explanations\n\nA ranks momentum, B ranks LR probability, and F weights opportunity/risk percentiles at 25%/75%. Below, decision inputs and overlaps are separate from subsequent outcomes. Full files retain all selected and rejected candidates.')
    for date in ['2014-12-31','2019-12-31','2021-12-31']:
        md('### '+date)
        code(f"explanations=pd.read_csv(OUT/'shortlist_explanations.csv')\ndisplay(explanations[(explanations.decision_date=='{date}') & explanations.selected])\noverlap=pd.read_csv(OUT/'shortlist_overlap.csv')\ndisplay(overlap[overlap.decision_date=='{date}'])\noutcomes=pd.read_csv(OUT/'shortlist_outcomes.csv')\ndisplay(outcomes[outcomes.decision_date=='{date}'][['strategy','industry','future_industry_return_3m','target_volatility_3m']])")
    md('## LR feature contributions around the cutoff\n\nContributions equal transformed input times fitted coefficient, plus intercept. Every sum reconciles to decision_function. Ranks 4–7 show selected and rejected candidates. Terms explain the fitted logit, not causation.')
    code("show('logistic_cutoff_examples')\nterms=pd.read_csv(OUT/'logistic_cutoff_contributions.csv')\ndisplay(terms[terms.contribution.ne(0)])\nchart('06_logit_cutoffs.png')")
    md('## Transaction-cost robustness\n\nFixed costs 0/10/25/50/100 bps; existing turnover, common cash start and an uncharged market benchmark. No retrospective strategy selection.')
    code("show('transaction_cost_sensitivity')\nchart('05_cost_sensitivity.png')")
    md('## Cross-task interpretation and limits\n\nThe report integrates all experiments, explicitly retaining negative findings, uncertainty, exploratory status and unproven claims.')
    code("display(Markdown((OUT/'robustness_summary.md').read_text()))\nlog=(OUT/'test_execution.log').read_text()\nassert log.rstrip().endswith('OK')\nprint(chr(10).join(log.strip().splitlines()[-4:]))")
    nbf.write(nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'sector-rotation','display_name':'Python (sector-rotation)','language':'python'}}),ROOT/'notebooks/07_robustness_and_explainability.ipynb')


if __name__=='__main__':main()
