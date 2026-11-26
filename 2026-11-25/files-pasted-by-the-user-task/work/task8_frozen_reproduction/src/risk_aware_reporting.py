"""Figures, narrative and reproducible notebook for frozen risk-aware rankings."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf
from risk_aware_selection import ROOT,OUT
from risk_reporting import table
from evaluation import drawdown_series
LABELS={'A':'A Momentum','B':'B LR probability','C':'C Momentum + historical risk','D':'D LR + historical risk','E':'E Momentum + forecast risk','F':'F LR + forecast risk','equal_weight':'Equal-weight 49','market':'Market'}


def main():
    performance=pd.read_csv(OUT/'portfolio_performance.csv'); gross=performance.query('cost_bps==0').set_index('strategy')
    monthly=pd.read_csv(OUT/'monthly_portfolio_returns.csv',parse_dates=['date'])
    comparisons=pd.read_csv(OUT/'quarterly_selection_comparison.csv',parse_dates=['decision_date'])
    examples=pd.read_csv(OUT/'worked_shortlist_examples.csv');stress=pd.read_csv(OUT/'stress_period_results.csv')
    validation=pd.read_csv(OUT/'validation_risk_weight_results.csv'); choice=json.loads((OUT/'selected_risk_weight.json').read_text())
    charts=OUT/'charts';charts.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(charts/name,dpi=150,bbox_inches='tight');plt.close(fig)
    for drawdown,name in [(False,'01_wealth.png'),(True,'03_drawdowns.png')]:
        fig,ax=plt.subplots(figsize=(12,6))
        for strategy,g in monthly.groupby('strategy'):
            r=g.sort_values('date').set_index('date').gross_return
            values=drawdown_series(r)*100 if drawdown else (1+r).cumprod()*100
            values=pd.concat([pd.Series([0 if drawdown else 100],index=[pd.Timestamp('2014-12-31')]),values])
            ax.plot(values,label=LABELS[strategy])
        ax.set(title='Gross portfolio drawdowns' if drawdown else 'Gross wealth · common January 2015 cash start',ylabel='Drawdown (%)' if drawdown else 'Wealth from $100',xlabel='Year');ax.legend(ncol=2,fontsize=8);save(fig,name)
    fig,ax=plt.subplots(figsize=(10,6))
    for strategy,row in gross.iterrows():
        ax.scatter(row.annualized_volatility*100,row.cagr*100,label=LABELS[strategy],s=65)
        ax.annotate(strategy,(row.annualized_volatility*100,row.cagr*100),xytext=(4,5),textcoords='offset points')
    ax.set(title='Portfolio risk and return · gross monthly metrics',xlabel='Annualized portfolio volatility (%)',ylabel='CAGR (%)');ax.legend(fontsize=8);save(fig,'02_risk_return.png')
    turnover=pd.read_csv(OUT/'turnover.csv',parse_dates=['holding_start'])
    fig,ax=plt.subplots(figsize=(12,5))
    for strategy,g in turnover[turnover.strategy!='market'].groupby('strategy'):ax.plot(g.holding_start,g.one_way_turnover*100,label=LABELS[strategy])
    ax.set(title='Quarterly one-way turnover',xlabel='Rebalance date',ylabel='Turnover (%)');ax.legend(ncol=2,fontsize=8);save(fig,'04_turnover.png')
    fig,ax=plt.subplots(figsize=(10,5)); gross.loc[list('ABCDEF'),['predicted_industry_volatility','realized_industry_volatility']].mul(100).plot.bar(ax=ax,rot=0)
    ax.set(title='Average volatility of selected individual industries',ylabel='Annualized volatility (%)',xlabel='Strategy');ax.legend(['Predicted','Realized']);save(fig,'05_industry_volatility.png')
    changes=examples[examples.strategy.isin(list('CDEF'))].groupby(['decision_date','strategy']).shortlist_change.apply(lambda x:(x=='entered').sum()).unstack()
    fig,ax=plt.subplots(figsize=(11,5));changes.plot.bar(ax=ax,rot=0);ax.set(title='New industries versus opportunity-only shortlist',ylabel='Entrants (out of five)',xlabel='Decision date');save(fig,'06_shortlist_changes.png')
    paired=[]
    for historical,predicted in [('C','E'),('D','F')]:
        for cost in [0,10,25]:
            p=performance.query('cost_bps==@cost').set_index('strategy')
            paired.append(dict(comparison=f'{predicted} minus {historical}',cost_bps=cost,**{metric:float(p.loc[predicted,metric]-p.loc[historical,metric]) for metric in ['cagr','annualized_volatility','sharpe_ratio','average_quarterly_turnover']}))
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'incremental_forecast_value.csv',index=False)
    explanations=[]
    for (date,strategy),g in examples[examples.strategy.isin(list('CDEF'))].groupby(['decision_date','strategy']):
        entrants=g[g.shortlist_change=='entered'];leavers=g[g.shortlist_change=='left']
        explanations.append(f"### {date} · strategy {strategy}\n\nEntered: {', '.join(entrants.industry) or 'none'}. Left: {', '.join(leavers.industry) or 'none'}.\n\n"+table(g[g.shortlist_change.isin(['entered','left'])][['industry','momentum_6m','predicted_probability','volatility_63d','predicted_volatility','opportunity_percentile','risk_attractiveness_percentile','combined_score','shortlist_change']]))
    lines=['# Task 6: risk-aware prospect selection',
      f"Shared validation-selected risk weight: **{choice['risk_weight']}**. This is a multi-criteria percentile-ranking heuristic, not expected return, a Sharpe forecast or mean-variance optimization.",
      'Strategy mapping: '+str(LABELS),
      '## Alignment and timing','Validation has 980 aligned rows across 20 quarters; historical evaluation has 2,156 rows across 44 quarters, with 49 unique industries each. Saved training-only Logistic Regression was used for validation. The already-selected XGBoost configuration was reconstructed on 11,613 training-only rows to verify its saved validation predictions; no hyperparameter search was repeated. Final pipelines and earlier artifacts are unchanged. All decisions use only momentum, LR probability, historical volatility and forecast volatility. Outcomes are joined after scoring.',
      '## Validation risk-weight choice',table(validation[validation.strategy.isin(list('CDEF'))][['risk_weight','strategy','sharpe_ratio','cagr','annualized_volatility']]),
      table(validation[validation.strategy.isin(list('CDEF'))].groupby('risk_weight').sharpe_ratio.mean().rename('mean_25bps_monthly_sharpe').reset_index()),
      'The zero-weight result is a reference, not a selection candidate. Positive candidates were 0.10, 0.25, 0.50 and 0.75. Maximize mean C–F net monthly Sharpe at 25 bps, then prefer smaller lambda for exact ties. The weight was locked before this task’s historical evaluation. No historical sensitivity tuning was performed.',
      '## Historical portfolio results',table(performance[['strategy','cost_bps','cagr','annualized_volatility','sharpe_ratio','sortino_ratio','maximum_drawdown','final_wealth_100']]),
      table(performance.query('cost_bps==0')[['strategy','precision_at_5','quarterly_market_outperformance','average_quarterly_excess_return','average_quarterly_turnover','shortlist_overlap','predicted_industry_volatility','realized_industry_volatility']]),
      'All quantities are decimals except ratios, overlap counts and dollar wealth. Portfolio volatility is computed from monthly portfolio returns; average individual-industry volatility is a distinct quantity, not a portfolio risk estimate. Quarterly excess return above uses the broad market; RF-relative excess is separately saved. Precision@5 is gross individual outperformance. These shortlist metrics are undefined for the 49-industry and market benchmarks and remain blank.',
      '## Incremental decision value of forecast risk',table(paired),
      'The paired E−C and F−D differences isolate forecast versus historical risk with the same opportunity signal and lambda. These are retrospective comparisons, not new strategy-selection rules. No final strategy is selected by its historical winner.',
      '## Research interpretation']
    for risk,base in [('C','A'),('D','B'),('E','A'),('F','B')]:
        a,b=gross.loc[risk],gross.loc[base]
        lines.append(f"{risk} versus {base}: portfolio volatility changes by {(a.annualized_volatility-b.annualized_volatility)*100:+.2f} pp, CAGR by {(a.cagr-b.cagr)*100:+.2f} pp, Sharpe by {a.sharpe_ratio-b.sharpe_ratio:+.3f}, and quarterly turnover by {(a.average_quarterly_turnover-b.average_quarterly_turnover)*100:+.2f} pp. A negative CAGR difference is return sacrificed; positive means no realized return sacrifice in this sample.")
    lines.extend(['## Financial stress',table(stress),
      'COVID is 2020 Q1; the 2022 column compounds all four quarters. Remaining-quarter compounded return is a disconnected descriptive aggregate, not a continuous tradable holding period. Risk ranking can lower exposure to historically volatile industries but cannot foresee a common shock; Task 5 forecasts substantially underestimated COVID volatility.',
      '## Scoring and shortlist explanations','For each quarter, average ranks handle input ties and (rank−1)/(49−1) normalizes them. Opportunity ranks ascend and volatility ranks descend. Combined score = (1−lambda)×opportunity percentile + lambda×risk attractiveness. Final ties resolve by ascending industry. At lambda 0 the ordering matches the relevant opportunity-only baseline. Every quarter selects five unique industries with 20% initial weights.',
      *explanations,
      'worked_shortlist_examples.csv retains all 49 selected/rejected candidates for all six strategies at the three predefined decisions. Each row includes its fifth-place cutoff and a decision-only explanation. Subsequent returns and realized volatility are separate evidence and never explain why an industry was selected.',
      '## Accounting and safeguards','The existing Task 2 engine, buy-and-hold accounting and cost functions are reused. All active strategies start in cash at each comparison period, have initial one-way turnover 1, and drift for three months. Cost c×turnover is charged before the first holding-month return. Market is an uncharged benchmark. A and B reproduce Task 4 monthly gross and 10/25-bps returns within numerical tolerance. Monthly-frequency metrics are primary; drawdown includes initial wealth.',
      '## Limitations','Twenty validation quarters support a further lambda selection on top of prior model selection; uncertainty and validation overfitting remain. Training labels overlap and industries share shocks. The historical evaluation period was inspected in previous tasks and is not untouched. The high selected lambda heavily emphasizes relative low risk; percentile scores discard risk magnitudes and do not estimate covariance or optimize capital. Reduced individual-industry volatility does not guarantee better portfolio risk or returns. Research portfolios are revised, publication timing is unverified, and transaction costs are illustrative. No statistical significance, causation or live-performance claim is made. No macro variables, new predictors, walk-forward retraining or advanced optimization were added.'])
    (OUT/'risk_aware_summary.md').write_text('\n\n'.join(lines)+'\n')
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s))
    def code(s):cells.append(nbf.v4.new_code_cell(s))
    md('# Task 6 — Risk-aware industry prospect selection\n\nCombine frozen opportunity probabilities and risk forecasts through an interpretable percentile heuristic. Select five equal-weight industries each quarter. Historical risk and forecast risk use exactly the same scoring rule; this is not expected return or portfolio optimization.')
    code("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\nROOT=Path.cwd() if (Path.cwd()/'src').exists() else Path.cwd().parent\nOUT=ROOT/'results/risk_aware'\ndef show(name): display(pd.read_csv(OUT/(name+'.csv')))\ndef chart(name): display(Image(filename=str(OUT/'charts'/name),width=1050))")
    md('## Prediction alignment and leakage prevention\n\nValidation uses training-only selected models. Historical evaluation uses frozen final forecasts. All joins require one-to-one identical keys; decision inputs exclude future outcomes.')
    code("show('merged_predictions')\nprint(json.loads((OUT/'validation_prediction_provenance.json').read_text()))\npred=pd.read_csv(OUT/'merged_predictions.csv')\nassert len(pred)==2156 and pred.groupby('decision_date').size().eq(49).all()\nassert not pred.duplicated(['decision_date','industry']).any()")
    md('## Cross-sectional scoring\n\nAverage ranks handle ties. Normalize (rank−1)/(N−1). Higher opportunity and lower risk are attractive. Weight 0 reproduces opportunity-only ordering, and final score ties break by industry identifier. A/B are momentum/LR; C/D add historical risk; E/F add forecast risk.')
    code("scores=pd.read_csv(OUT/'quarterly_scores.csv')\ndisplay(scores.head(10))\nassert scores[scores.selected].groupby(['strategy','decision_date']).size().eq(5).all()")
    md('## Validation-only shared weight\n\nSelect from 0.10/0.25/0.50/0.75 using mean C–F net monthly Sharpe at 25 bps. The zero-weight reference is not a candidate. Common cash-start accounting applies. Only 20 validation quarters support this extra layer of selection.')
    code("show('validation_risk_weight_results')\nselection=json.loads((OUT/'selected_risk_weight.json').read_text())\naudit=json.loads((OUT/'evaluation_audit.json').read_text())\nassert selection['selected_utc'] < audit['evaluated_utc']\nprint(selection)")
    md('## Historical portfolio results\n\nWeights begin at 20% and drift for three months. Costs use Task 2 one-way turnover. A/B reproduce Task 4; no previous output is overwritten. Individual-industry average volatility differs from monthly portfolio volatility.')
    code("show('portfolio_performance')\nchart('01_wealth.png')\nchart('02_risk_return.png')\nchart('03_drawdowns.png')")
    md('## Forecast risk versus historical risk\n\nCompare E with C and F with D at the same lambda. These are retrospective contrasts, not a historical-performance-based strategy choice.')
    code("show('incremental_forecast_value')\nchart('04_turnover.png')\nchart('05_industry_volatility.png')")
    md('## Three worked shortlist decisions\n\nEach example retains selected and rejected industries. Entry/exit explanations use opportunity percentile, risk attractiveness and the score cutoff. Outcomes are shown separately as evaluation evidence.')
    code("examples=pd.read_csv(OUT/'worked_shortlist_examples.csv')\nchart('06_shortlist_changes.png')")
    for date in ['2014-12-31','2019-12-31','2021-12-31']:
        md('### Decision '+date)
        code(f"example=examples[examples.decision_date=='{date}']\ndisplay(example[['strategy','industry','momentum_6m','predicted_probability','volatility_63d','predicted_volatility','opportunity_percentile','risk_attractiveness_percentile','combined_score','selected','shortlist_change']])\ndisplay(example[example.shortlist_change.isin(['entered','left'])][['strategy','industry','decision_explanation']])\ndisplay(example[example.selected][['strategy','industry','future_industry_return_3m','target_volatility_3m']])")
    md('## Stress and conclusions\n\nThe report below addresses risk reduction, return sacrifice, turnover, forecast risk’s incremental value and why shortlists change. No significance claim is made; prior inspection, dependence, overlapping outcomes and repeated validation selection limit interpretation.')
    code("show('stress_period_results')\ndisplay(Markdown((OUT/'risk_aware_summary.md').read_text()))")
    code("log=(OUT/'test_execution.log').read_text()\nassert log.rstrip().endswith('OK')\nprint(chr(10).join(log.strip().splitlines()[-4:]))")
    nbf.write(nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'sector-rotation','display_name':'Python (sector-rotation)','language':'python'}}),ROOT/'notebooks/06_risk_aware_selection.ipynb')


if __name__=='__main__':main()
