"""Read-only consolidation of validated experiments into academic deliverables."""
from pathlib import Path
import json,re,hashlib,shutil
import pandas as pd
import numpy as np
from risk_reporting import table
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/final'
TITLE='ML-Driven Industry Rotation: Opportunity Prediction and Risk-Aware Prospect Selection'
LABELS={'A':'Six-month momentum','B':'LR opportunity','C':'Momentum + historical risk','D':'LR + historical risk','E':'Momentum + forecast risk','F':'LR + forecast risk','equal_weight':'Equal-weight 49','market':'Broad market','xgboost':'XGBoost opportunity','momentum_12_1':'12–1 momentum','risk_adjusted_momentum':'Risk-adjusted momentum'}
LIMITS=['The five-industry mandate is assumed, not a verified restriction at a named fund.','Research portfolios are not directly tradable securities.','Historical source data are revised; publication-time availability is unverified.','Monthly training outcomes overlap and industries are cross-sectionally dependent.','Only 20 validation quarters and 44 historical evaluation quarters are available.','Baseline evaluation was previously inspected; this is not an untouched holdout.','Repeated validation selection introduces additional model-selection uncertainty.','Opportunity classifiers have weak discrimination and binary labels ignore return magnitudes.','Fixed models do not adapt to changing relationships.','Volatility forecasts severely underestimate unexpected shocks.','Percentile scores discard magnitudes; individual-industry volatility does not model portfolio covariance.','Costs are illustrative; taxes, liquidity, market impact and execution lags are not fully modeled.','Bootstrap intervals are conditional on fitted strategies and this historical sample.']
REFS=[('French data library','https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html','Four financial datasets; copyright notice; no explicit redistribution grant found'),('49-industry definitions','https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes49.zip','Official identifiers and descriptions'),('Fama and French (1993), Common risk factors in the returns on stocks and bonds','https://doi.org/10.1016/0304-405X(93)90023-5','Market, size and value factor interpretation'),('Jegadeesh and Titman (1993), Returns to Buying Winners and Selling Losers','https://doi.org/10.1111/j.1540-6261.1993.tb04702.x','Momentum context; our industry long-only rules differ'),('Corsi (2009), A Simple Approximate Long-Memory Model of Realized Volatility','https://doi.org/10.1093/jjfinec/nbp001','HAR inspiration; our horizon and target are an adaptation'),('Chen and Guestrin (2016), XGBoost: A Scalable Tree Boosting System','https://arxiv.org/abs/1603.02754','Tree boosting'),('Künsch (1989), The Jackknife and the Bootstrap for General Stationary Observations','https://doi.org/10.1214/aos/1176347265','Dependent-observation block resampling'),('IMF Global Financial Stability Report, October 2024, Chapter 3','https://www.imf.org/en/Publications/GFSR/Issues/2024/10/22/global-financial-stability-report-october-2024','AI uses and risks in capital markets')]


def read(path):return pd.read_csv(ROOT/path)

def main():
    OUT.mkdir(exist_ok=True);(OUT/'presentation').mkdir(exist_ok=True)
    datasets=[]
    for name in ['industry_returns_monthly','industry_returns_daily','market_factors_monthly','market_factors_daily','industry_ml_panel','industry_ml_quarterly']:
        p=ROOT/'data/processed'/f'{name}.csv';d=pd.read_csv(p);date='decision_date' if 'decision_date' in d else 'date'
        datasets.append(dict(dataset=name,rows=len(d),csv_columns=len(d.columns),data_columns=len(d.columns)-1,first_date=d[date].min(),last_date=d[date].max(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    summary=pd.DataFrame(datasets);summary.to_csv(OUT/'dataset_summary.csv',index=False)
    assert summary.rows.tolist()==[1203,26338,1203,26338,21168,7056]
    source=(OUT/'sources/Siccodes49.txt').read_text()
    industries=[dict(number=int(m[1]),industry=m[2],official_description=m[3].strip()) for line in source.splitlines() if (m:=re.match(r'^\s*(\d+)\s+([A-Za-z]+)\s+(.+)$',line))]
    dictionary=pd.DataFrame(industries);assert len(dictionary)==49
    assert set(dictionary.industry)==set(read('data/processed/industry_returns_monthly.csv').columns)-{'date'}
    dictionary.to_csv(OUT/'industry_dictionary.csv',index=False)
    manifest=json.loads((ROOT/'results/features/feature_manifest.json').read_text())
    opportunity=json.loads((ROOT/'results/opportunity/selected_model_configs.json').read_text())
    risk=json.loads((ROOT/'results/risk/selected_model_configs.json').read_text())
    riskfeatures=next(c['features'] for c in risk['configurations'] if c['id']==risk['preferred'])
    features=read('results/features/feature_dictionary.csv')
    for name,values in [('available_opportunity',manifest['opportunity_features']),('available_risk',manifest['risk_features']),('selected_opportunity',opportunity['selected']['logistic_regression']['features']),('selected_risk',riskfeatures)]:features[name]=features.feature.isin(values)
    features.to_csv(OUT/'feature_dictionary.csv',index=False)
    core=read('results/risk_aware/portfolio_performance.csv');core['source']='results/risk_aware/portfolio_performance.csv'
    xgb=read('results/opportunity/portfolio_performance.csv').query("strategy=='xgboost' and frequency=='monthly'").copy();xgb['source']='results/opportunity/portfolio_performance.csv'
    xgb=xgb.rename(columns={'average_shortlist_overlap':'shortlist_overlap'})
    extra=read('results/robustness/additional_baseline_performance.csv').query("strategy in ['momentum_12_1','risk_adjusted_momentum'] and cost_bps in [0,10,25]").copy();extra['source']='results/robustness/additional_baseline_performance.csv'
    panel=read('data/processed/industry_ml_quarterly.csv')
    ranks=read('results/robustness/additional_baseline_rankings.csv');sel=ranks[ranks.selected].merge(panel[['decision_date','industry','target_outperformance','target_volatility_3m']],on=['decision_date','industry'],validate='many_to_one')
    returns=read('results/robustness/quarterly_performance.csv')
    monthly_extra=read('results/robustness/monthly_portfolio_returns.csv')
    for strategy in extra.strategy.unique():
        first=monthly_extra[monthly_extra.strategy.eq(strategy)].sort_values('date').groupby('decision_date').first()
        turnover=(1-(1+first.net_return_25bps)/(1+first.gross_return))/.0025
        extra.loc[extra.strategy.eq(strategy),'average_quarterly_turnover']=turnover.mean()
        s=sel[sel.strategy==strategy];groups=list(s.groupby('decision_date',sort=True));overlap=np.mean([len(set(a.industry)&set(b.industry)) for (_,a),(_,b) in zip(groups,groups[1:])])
        extra.loc[extra.strategy==strategy,'precision_at_5']=s.target_outperformance.mean();extra.loc[extra.strategy==strategy,'realized_industry_volatility']=s.target_volatility_3m.mean();extra.loc[extra.strategy==strategy,'shortlist_overlap']=overlap
        for cost in [0,10,25]:
            q=returns[returns.strategy==strategy];extra.loc[(extra.strategy==strategy)&extra.cost_bps.eq(cost),'quarterly_market_outperformance']=(q[f'net_return_{cost}bps']>q.market_return+1e-12).mean()
    xsel=read('results/opportunity/quarterly_selections.csv').query("strategy=='xgboost'").merge(panel[['decision_date','industry','target_volatility_3m']],on=['decision_date','industry'])
    xgb['realized_industry_volatility']=xsel.target_volatility_3m.mean()
    perf=pd.concat([core,xgb,extra],ignore_index=True);perf['label']=perf.strategy.map(LABELS)
    perf['category']=np.select([perf.strategy.isin(['equal_weight','market']),perf.strategy.isin(['momentum_12_1','risk_adjusted_momentum'])],['benchmark','exploratory'],default='core')
    perf.to_csv(OUT/'final_strategy_performance.csv',index=False);assert len(perf)==33
    model=pd.concat([read('results/opportunity/classification_metrics.csv').assign(task='opportunity'),read('results/risk/regression_metrics.csv').assign(task='volatility')],ignore_index=True)
    model.to_csv(OUT/'model_comparison.csv',index=False)
    shutil.copy2(ROOT/'results/robustness/bootstrap_confidence_intervals.csv',OUT/'robustness_summary.csv')
    ex=read('results/risk_aware/worked_shortlist_examples.csv').query("strategy in ['A','B','F']").copy()
    ex=ex.merge(panel[['decision_date','industry','momentum_12_1','beta_252d']],on=['decision_date','industry'],validate='many_to_one').merge(dictionary[['industry','official_description']],on='industry',validate='many_to_one')
    ex.to_csv(OUT/'worked_shortlist_comparison.csv',index=False)
    terms=read('results/robustness/logistic_feature_contributions.csv');chosen=terms[terms.decision_date.eq('2014-12-31') & terms.industry.isin(['Ships','LabEq','Rtail','Clths'])]
    significant=chosen[chosen.contribution.ne(0)].sort_values(['industry','contribution'],ascending=[True,False])
    q=read('results/risk_aware/quarterly_portfolio_returns.csv').query("decision_date=='2014-12-31' and strategy in ['A','B','F','market']")
    worked=['# A real decision: 31 December 2014','The hypothetical fund has five slots. All inputs below precede January–March 2015 outcomes. Labels use official French descriptions.',table(ex[ex.decision_date.eq('2014-12-31')&ex.selected][['strategy','rank','industry','official_description','predicted_probability','momentum_6m','momentum_12_1','volatility_63d','beta_252d','predicted_volatility','opportunity_percentile','risk_attractiveness_percentile','combined_score']]),
      'Momentum chooses Trans, Rtail, Clths, Guns and Hlth. LR chooses Ships, Trans, Guns, Hlth and LabEq. Ships and LabEq replace Rtail and Clths because their total fitted logits rank higher, not because their later returns were known. Ships benefits from +0.10074 for standardized 63-day volatility, +0.07632 for its industry category and +0.05774 for six-month momentum, whereas Retail has −0.06466 and −0.05454 for those numeric terms. These are fitted associations, not causal financial rules. The next table provides their actual nonzero contributions, including industry effects and intercept. Compare conditional coefficients rather than one feature in isolation.',table(significant),
      'Retail enters F with opportunity percentile 0.4375, risk attractiveness 0.958333 and score 0.25×0.4375+0.75×0.958333=0.828125. The risk-heavy heuristic changes priorities toward relatively stable industries. It does not estimate an expected return or Sharpe.',
      '## Subsequent evidence, separate from the decision',table(q[['strategy','gross_return','net_return_25bps','market_return']]),'The complete December 2019 and December 2021 examples are in worked_shortlist_comparison.csv. Future returns are never used to explain original entries.']
    (OUT/'worked_decision_example.md').write_text('\n\n'.join(worked))
    target='''# Targets and information timing

Opportunity: y=1 when product(1+industry returns over t+1:t+3) exceeds product(1+market returns over the same calendar months); ties are 0 and incomplete outcomes remain missing. LR estimates a conditional probability directly. It does not separately forecast market returns or absolute industry returns. Future market returns construct historical labels and evaluation outcomes only.

Risk: sample standard deviation (ddof=1) of daily industry returns during the next three calendar months, multiplied by sqrt(252). The window uses actual required daily dates, not a fixed 63-future-day assumption. HAR logs predictors and target; XGBoost logs only target. Forecasts exponentiate log predictions without bias correction and need not equal a conditional arithmetic mean. Invalid or nonpositive log inputs fail explicitly.

12–1 momentum in this implementation compounds 11 monthly returns from t−11 through t−1, excluding decision month t. Historical daily volatility uses sample SD times sqrt(252). Beta uses 252 aligned daily industry/market excess returns: covariance(industry−RF,market−RF)/variance(market−RF). SMB is a size spread (small minus big), HML a value spread (high minus low book-to-market); their three-month features sum monthly factor returns.

Outcome-defined partitions: 1990–2009 train (11,613 monthly, 3,871 quarterly); 2010–2014 validation (2,842 monthly, 980 quarterly); 2015–2025 historical evaluation (6,370 monthly, 2,156 quarterly). Cross-boundary windows are purged, all 2026 outcomes excluded. Monthly fitting and quarterly selection use eligible flags. Training-only preprocessing precedes refitting on 14,455 monthly development rows. Final models remain frozen. Monthly labels overlap and industries share shocks; random row splitting would mix related past/future outcomes. The historical period was previously inspected and is not pristine.
'''
    (OUT/'target_definitions.md').write_text(target)
    download=json.loads((ROOT/'data/raw/download_manifest.json').read_text())
    sources=['# Data sources and permissions','Four original datasets from the Kenneth French Data Library; September 2026 CRSP vintage acquired 25 November 2026. Raw archives and original CSV bytes are preserved. Research targets stop December 2025; earlier records provide lookbacks.',table(pd.DataFrame([{'archive':d['archive'],'url':d['url'],'sha256':d['sha256'],'download_utc':d['first_recorded_utc']} for d in download['datasets']])),table(summary),
      'Companies are value weighted within each industry. The strategy equal weights five industry allocations at formation, then allows monthly drift. Source percentages become decimals; −99.99/−999 sentinels become missing before conversion. No imputation or clipping; extreme returns are retained and flagged. Dates are sorted and aligned; historical publication availability is not independently verified.',
      'Copyright Eugene F. Fama and Kenneth R. French appears on the library. An explicit data redistribution licence was not established. Public downloading is not permission to redistribute. The clean submission omits raw and processed financial datasets; the team must confirm an approved university process for submitting the preserved vintage separately. Acquisition URLs and checksums are included. Updated online vintages may differ.',
      '## Verified methodological references']
    sources.extend(f'- [{name}]({url}): {use}.' for name,url,use in REFS)
    sources.append('References verified 25 November 2026 via official publisher/repository/library or IMF pages. Corsi DOI redirect was blocked in one tool; its publisher search record verified title, author, year and DOI. No Gu/Kelly/Xiu citation is needed for implemented methods. The original assignment brief was not found in the repository; the supplied Task 8 academic context is used.')
    (OUT/'data_sources.md').write_text('\n\n'.join(sources));pd.DataFrame(REFS,columns=['title','url','relevance']).to_csv(OUT/'verified_references.csv',index=False)
    (OUT/'limitations.md').write_text('# Limitations\n\n'+'\n'.join('- '+x for x in LIMITS))
    findings='''# Research findings

Opportunity prediction remains weak: LR pooled AUC 0.4983, within-quarter AUC 0.5339, Precision@5 48.18% versus momentum 45.91%. Five extra hits in 220 selections are not strong evidence of reliable prediction. Binary outperformance probability differs from expected excess return. LR gross CAGR 16.35% is encouraging but highly uncertain.

Complexity did not consistently help. LR beat XGBoost opportunity portfolios; adding market context reduced best validation Precision@5. HAR was competitive with volatility XGBoost. The validation-selected risk model used only three historical volatility inputs.

XGBoost risk MAE was 5.862 pp versus recent persistence 6.788 pp, a 13.6% reduction. HAR's 5.796 pp was slightly better historically, but selection remains validation-based. Persistence already ranks industry risk strongly. Oil at December 2019 was forecast at 18.48% volatility and realized 82.24%: shocks remain difficult.

Risk-aware selection reduced historical portfolio volatility and forecast risk reduced turnover, with return sacrifice. F gross CAGR/volatility/Sharpe were 10.20%/12.86%/0.671 versus B's 16.35%/18.84%/0.799. Better risk prediction did not improve this business outcome across every objective.

LR-minus-momentum primary conditional CAGR interval spans −7.67 to +11.12 pp around +2.73 pp. The corresponding Sharpe, mean quarterly return and Precision@5 intervals all include zero. Relative performance varied by subperiod. This statement refers to the LR return-advantage intervals, not every interval across all metrics: F−D volatility intervals excluded zero in Task 7.

ML can support information processing and risk decisions without reliably forecasting future absolute market returns. Practical value depends on the business objective, prediction target, decision policy, costs and risk-return preferences. This historical simulation does not establish a live market-beating strategy.
'''
    (OUT/'research_findings.md').write_text(findings)
    gross=perf.query('cost_bps==0')[['label','category','cagr','annualized_volatility','sharpe_ratio','maximum_drawdown','final_wealth_100']]
    sections=[('Executive summary',findings),('Business problem','A hypothetical concentrated US equity fund has N=49 industry prospects and an assumed K=5 allocation mandate. Quarterly long-only selections start at 20% each and hold three calendar months with monthly weight drift and quarterly rebalancing. This is research simulation, not a live recommendation.'),('Research questions','Can ML improve prospect selection over momentum, and can forecast risk improve decisions beyond historical risk?'),('Data sources',(OUT/'data_sources.md').read_text()),('Data preprocessing','Raw bytes and checksums preserved; four actual financial datasets. One supervised row is one industry at a decision date. Features, identifiers, labels and evaluation metadata are separate. See dataset_summary.csv and target_definitions.md.'),('Traditional momentum benchmark','Compound six calendar months through decision month, rank descending, choose five; identifier breaks ties. A gross CAGR 13.62%, volatility 21.22%, Sharpe 0.618, Precision@5 45.91%. Market CAGR 13.32% and volatility 15.54%.'),('Financial features',table(features)),('Prediction targets',target),('Experimental methodology',target.split('Outcome-defined partitions:')[1]),('Opportunity modeling',(ROOT/'results/opportunity/opportunity_summary.md').read_text()),('Volatility forecasting',(ROOT/'results/risk/risk_summary.md').read_text()),('Risk-aware decision methodology','S=(1−lambda)×opportunity percentile+lambda×reversed volatility percentile. Average ties normalized (rank−1)/(N−1). Lambda .75 selected by mean validation C–F monthly net Sharpe at 25 bps across 20 quarters, upper end of [.1,.25,.5,.75]. It is a heuristic that discards magnitudes and ignores covariance. A/B no risk, C/D historical risk, E/F forecast risk for momentum/LR respectively.'),('Actual shortlist comparisons','\n\n'.join(worked)),('Historical financial outcomes',table(gross)+'\n\nAll 33 strategy/cost rows use common cash start and monthly-frequency metrics. Market has no modeled trading costs. Precision@5 and five-name overlap are not applicable to broad benchmarks. Existing metrics with different names were harmonized explicitly.'),('Robustness and uncertainty analysis',(ROOT/'results/robustness/robustness_summary.md').read_text()),('Business implications',findings),('Limitations','\n'.join('- '+x for x in LIMITS)),('Future research','Not implemented: expected-excess-return regression, point-in-time fundamentals, macro interactions, walk-forward retraining, covariance-aware and cost-aware allocation, tradable ETFs.'),('Reproduction instructions','Run python reproduce_project.py --help. Default uses an isolated copy and preserved local vintage. --frozen-experiment avoids hyperparameter selection or refitting; --full-rebuild reproduces prescribed historical searches in isolation. --updated-data is explicit opt-in and changes vintage. See README and SUBMISSION_CHECKLIST.md.')]
    (OUT/'project_summary.md').write_text('# '+TITLE+'\n\n'+'\n\n'.join(f'## {i}. {name}\n\n{body}' for i,(name,body) in enumerate(sections,1)))
    (OUT/'project_one_pager.md').write_text('# '+TITLE+'\n\n**Machine Learning for Business Analytics · MS in AI · Plaksha University**\n\nA hypothetical US fund must choose five of 49 industry opportunities every quarter. We compare momentum with ML probabilities and risk-aware rankings using four public Kenneth French datasets. Each supervised row is an industry at a historical month-end. Training uses outcomes 1990–2009, validation 2010–2014, historical evaluation 2015–2025.\n\nLR predicts outperformance probability; XGBoost forecasts volatility. Final models and lambda=.75 remain frozen. Five selected industries receive equal initial allocations, drift monthly and rebalance quarterly. Costs are explicit.\n\nLR has 16.35% gross historical CAGR versus momentum 13.62%, but pooled classification AUC is 0.4983 and the CAGR difference interval spans zero. Risk forecasting reduces MAE about 13.6% versus recent persistence, yet misses the COVID shock. Combining risk and opportunity lowers volatility but sacrifices return: F CAGR 10.20%, volatility 12.86%, Sharpe 0.671 versus LR Sharpe 0.799.\n\nThe central lesson is that better prediction metrics do not automatically improve business outcomes. Simple models are competitive. No reliable future market-beating claim is justified.\n\nThe five-slot mandate is assumed; portfolios are not directly tradable. Revised data, unverified publication timing, overlapping labels, dependence, limited quarters, repeated validation selection and illustrative costs limit inference. No covariance optimization or live deployment is implemented.\n\nDeliverables: editable 12-minute presentation with technical appendix, reproducible code, data-source/checksum manifest, validated results and Q&A preparation. Team members must divide speaking sections and confirm data submission permissions.\n')
    discrepancies=['No numerical reference mismatch found in dataset counts or core rounded metrics.','Slide timings supplied in Task 8 sum to 720 seconds and are retained.','Official labels replace informal shortcuts: Ships = Shipbuilding, Railroad Equipment; Meals = Restaurants, Hotels, Motels; Hshld = Consumer Goods.','Task 8 says conditional intervals span zero: this is true for the listed LR advantage intervals, not every volatility-difference interval. Final narrative clarifies scope.','Feature manifest order is authoritative; final LR has eight raw inputs and final risk XGBoost three.','Original assignment brief and team names were not found; do not invent them.']
    (OUT/'reconciliation_notes.md').write_text('# Reconciliation decisions\n\n'+'\n'.join('- '+x for x in discrepancies))
    print('Consolidated',len(perf),'strategy/cost rows,',len(features),'features and',len(dictionary),'official industries')


if __name__=='__main__':main()
