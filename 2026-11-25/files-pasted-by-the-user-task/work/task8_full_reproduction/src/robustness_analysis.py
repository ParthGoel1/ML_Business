"""Diagnostics only: fixed benchmarks, paired block uncertainty and attribution."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from backtest import run_backtest,load_inputs,apply_cost
from evaluation import investment_metrics,verify_accounting
from train_opportunity_models import sha256,write_json,utc_now,load_manifest,model_matrix
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/robustness'
PRIOR=ROOT/'results/risk_aware'
PAIRS=[('B','A'),('F','B'),('F','D'),('E','C')]
KEYS=['decision_date','industry']


def baseline_rank(frame,rule):
    cols=KEYS+(['momentum_12_1'] if rule=='momentum_12_1' else ['momentum_6m','volatility_63d'])
    result=frame[cols].copy()
    if result.duplicated(KEYS).any() or not result.groupby('decision_date').size().eq(49).all(): raise ValueError('Invalid universe')
    if not np.isfinite(result[cols[2:]]).all().all(): raise ValueError('Invalid historical features')
    if rule=='momentum_12_1': result['score']=result.momentum_12_1
    elif rule=='risk_adjusted_momentum':
        if (result.volatility_63d<=0).any(): raise ValueError('Nonpositive volatility denominator')
        result['score']=result.momentum_6m/result.volatility_63d
    else: raise ValueError('Unknown rule')
    result=result.sort_values(['decision_date','score','industry'],ascending=[True,False,True])
    result['rank']=result.groupby('decision_date').cumcount()+1
    result['selected']=result['rank']<=5
    return result


def block_indices(n,block,repetitions=10000,seed=42):
    """Noncircular overlapping moving blocks; trim last block to n quarters."""
    if not 1<=block<=n: raise ValueError('Invalid block length')
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n-block+1,size=(repetitions,int(np.ceil(n/block))))
    return (starts[:,:,None]+np.arange(block)).reshape(repetitions,-1)[:,:n]


def bootstrap_statistics(monthly,rf,indices):
    # Each row of monthly is one chronological three-month quarter.
    sampled=monthly[indices].reshape(len(indices),-1)
    rates=rf[indices].reshape(len(indices),-1)
    excess=sampled-rates
    return {'cagr':np.expm1(np.log1p(sampled).sum(axis=1)*12/sampled.shape[1]),
            'sharpe_ratio':excess.mean(axis=1)/excess.std(axis=1,ddof=1)*np.sqrt(12),
            'annualized_volatility':sampled.std(axis=1,ddof=1)*np.sqrt(12)}


def contribution(return_values,weight=.2):
    values=np.asarray(return_values,dtype=float)
    if not np.isfinite(values).all(): raise ValueError('Invalid attribution inputs')
    return weight*values


def logit_decomposition(model,frame):
    X=model_matrix(frame,model.opportunity_features_,load_manifest())
    values=model.named_steps['preprocess'].transform(X)
    coef=model.named_steps['classifier'].coef_[0]
    terms=np.asarray(values)*coef
    intercept=float(model.named_steps['classifier'].intercept_[0])
    decision=model.decision_function(X)
    np.testing.assert_allclose(terms.sum(axis=1)+intercept,decision,atol=1e-12,rtol=0)
    return terms,intercept,decision


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'experiment_config.json',dict(created_utc=utc_now(),seed=42,replications=10000,primary_block_quarters=4,
        sensitivity_blocks=[2,8],pairs=PAIRS,cost_bps=[0,10,25,50,100],subperiods=[['2015-01','2019-12'],['2020-01','2021-12'],['2022-01','2025-12']],
        interpretation='Conditional diagnostic and exploratory baselines; no selection or refitting',risk_weight=.75,
        frozen_model_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [ROOT/'results/opportunity/models/logistic_regression.joblib',ROOT/'results/risk/models/xgb_A_d2_n100_lr0.03.joblib']}))
    assert json.loads((PRIOR/'selected_risk_weight.json').read_text())['risk_weight']==.75
    monthly=pd.read_csv(PRIOR/'monthly_portfolio_returns.csv',parse_dates=['date','holding_end','decision_date'])
    quarterly=pd.read_csv(PRIOR/'quarterly_portfolio_returns.csv',parse_dates=['date','holding_end','decision_date'])
    turnover=pd.read_csv(PRIOR/'turnover.csv',parse_dates=['decision_date','holding_start','holding_end'])
    selections=pd.read_csv(PRIOR/'quarterly_selections.csv',parse_dates=['decision_date'])
    panel=pd.read_csv(ROOT/'data/processed/industry_ml_quarterly.csv',parse_dates=['decision_date'])
    panel=panel[panel.eligible_opportunity & panel.split.eq('historical_evaluation')].copy()
    allocations={};ranks=[]
    for rule in ['momentum_12_1','risk_adjusted_momentum']:
        rank=baseline_rank(panel,rule);rank['strategy']=rule;ranks.append(rank)
        allocations[rule]={date:pd.Series(.2,index=g.industry) for date,g in rank[rank.selected].groupby('decision_date')}
    industry,factors=load_inputs()
    outputs=run_backtest(industry,factors,{'start':'2015-01','end':'2025-12','cost_bps':[0,10,25,50,100]},additional_allocations=allocations)
    verify_accounting(outputs['monthly_portfolio_returns'],outputs['quarterly_portfolio_returns'],outputs['portfolio_weights'])
    oldA=monthly.query("strategy=='A'").sort_values('date');newA=outputs['monthly_portfolio_returns'].query("strategy=='momentum'").sort_values('date')
    np.testing.assert_allclose(oldA[['gross_return','net_return_10bps','net_return_25bps']],newA[['gross_return','net_return_10bps','net_return_25bps']],atol=2e-12,rtol=0)
    additional=pd.concat(ranks);additional.to_csv(OUT/'additional_baseline_rankings.csv',index=False)
    additional_selected=additional[additional.selected].merge(panel[KEYS+['future_industry_return_3m','target_outperformance']],on=KEYS,validate='many_to_one')
    selections=pd.concat([selections,additional_selected],ignore_index=True)
    monthly=pd.concat([monthly,outputs['monthly_portfolio_returns'].query('strategy in @allocations')],ignore_index=True)
    quarterly=pd.concat([quarterly,outputs['quarterly_portfolio_returns'].query('strategy in @allocations')],ignore_index=True)
    turnover=pd.concat([turnover,outputs['turnover'].query('strategy in @allocations')],ignore_index=True)
    for cost in [0,10,25,50,100]:
        col=f'net_return_{cost}bps'
        for (strategy,date),g in monthly.groupby(['strategy','decision_date']):
            g=g.sort_values('date');trade=turnover[(turnover.strategy==strategy)&(turnover.decision_date==date)].iloc[0]
            net=apply_cost(g.gross_return,0 if strategy=='market' else trade.one_way_turnover,cost)
            if col in monthly and monthly.loc[g.index,col].notna().all(): np.testing.assert_allclose(net,monthly.loc[g.index,col],atol=2e-12,rtol=0)
            monthly.loc[g.index,col]=net
            quarterly.loc[(quarterly.strategy==strategy)&(quarterly.decision_date==date),col]=(1+net).prod()-1
    monthly.to_csv(OUT/'monthly_portfolio_returns.csv',index=False);quarterly.to_csv(OUT/'quarterly_performance.csv',index=False)
    metrics=[]
    for strategy,g in monthly.groupby('strategy'):
        g=g.sort_values('date')
        for cost in [0,10,25,50,100]:
            metrics.append(dict(strategy=strategy,cost_bps=cost,**investment_metrics(g[f'net_return_{cost}bps'],g.risk_free_rate,12)))
    metrics=pd.DataFrame(metrics);metrics.to_csv(OUT/'transaction_cost_sensitivity.csv',index=False)
    metrics[metrics.strategy.isin(['A','B',*allocations])].to_csv(OUT/'additional_baseline_performance.csv',index=False)
    hits=selections.groupby(['strategy','decision_date']).target_outperformance.sum().unstack('strategy').sort_index()/5
    paired=[];differences=[];intervals=[]
    dates=sorted(monthly.date.unique());assert len(dates)==132
    rf=monthly.query("strategy=='market'").sort_values('date').risk_free_rate.to_numpy().reshape(44,3)
    # One shared draw matrix per block length for every strategy, market, RF and hit-count series.
    for cost in [0,25]:
        column=f'net_return_{cost}bps';perf=metrics[metrics.cost_bps==cost].set_index('strategy')
        q=quarterly.pivot(index='decision_date',columns='strategy',values=column).sort_index()
        arrays={s:g.sort_values('date')[column].to_numpy().reshape(44,3) for s,g in monthly.groupby('strategy')}
        for left,right in PAIRS:
            diff=q[left]-q[right];name=f'{left}-{right}'
            row=dict(comparison=name,cost_bps=cost,mean_quarterly_return_difference=diff.mean(),median_quarterly_return_difference=diff.median(),fraction_positive=(diff>0).mean(),best_decision_date=str(diff.idxmax().date()),best_difference=diff.max(),worst_decision_date=str(diff.idxmin().date()),worst_difference=diff.min(),turnover_difference=turnover[turnover.strategy==left].one_way_turnover.mean()-turnover[turnover.strategy==right].one_way_turnover.mean())
            for metric in ['cagr','annualized_volatility','sharpe_ratio']:row[metric+'_difference']=perf.loc[left,metric]-perf.loc[right,metric]
            paired.append(row)
            differences.extend(dict(comparison=name,cost_bps=cost,decision_date=date,return_difference=value) for date,value in diff.items())
        for block in [4,2,8]:
            indices=block_indices(44,block)
            boot={s:bootstrap_statistics(arrays[s],rf,indices) for s in {*sum(([a,b] for a,b in PAIRS),[]),'market'}}
            for left,right in PAIRS:
                distributions={metric:boot[left][metric]-boot[right][metric] for metric in boot[left]}
                distributions['mean_quarterly_return']=(q[left].to_numpy()[indices]-q[right].to_numpy()[indices]).mean(axis=1)
                distributions['precision_at_5']=(hits[left].to_numpy()[indices]-hits[right].to_numpy()[indices]).mean(axis=1)
                for metric,values in distributions.items():
                    lo,hi=np.quantile(values,[.025,.975])
                    point=(hits[left]-hits[right]).mean() if metric=='precision_at_5' else (q[left]-q[right]).mean() if metric=='mean_quarterly_return' else perf.loc[left,metric]-perf.loc[right,metric]
                    intervals.append(dict(comparison=f'{left}-{right}',cost_bps=cost,block_quarters=block,replications=10000,metric=metric,estimate=point,lower_95=lo,upper_95=hi))
            print('Bootstrap complete',cost,block,flush=True)
    pd.DataFrame(paired).to_csv(OUT/'paired_strategy_comparisons.csv',index=False)
    pd.DataFrame(differences).to_csv(OUT/'quarterly_return_differences.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'bootstrap_confidence_intervals.csv',index=False)
    periods=[]
    for lo,hi in [('2015','2019'),('2020','2021'),('2022','2025')]:
        for strategy,g in monthly[monthly.date.dt.year.between(int(lo),int(hi))].groupby('strategy'):
            q=quarterly[(quarterly.strategy==strategy)&quarterly.date.dt.year.between(int(lo),int(hi))]
            t=turnover[(turnover.strategy==strategy)&turnover.holding_start.dt.year.between(int(lo),int(hi))]
            selected=selections[(selections.strategy==strategy)&selections.decision_date.isin(q.decision_date)]
            for cost in [0,25]:
                column=f'net_return_{cost}bps'
                periods.append(dict(period=f'{lo}-{hi}',strategy=strategy,cost_bps=cost,**investment_metrics(g[column],g.risk_free_rate,12),average_quarterly_market_excess=(q[column]-q.market_return).mean(),precision_at_5=selected.target_outperformance.mean(),turnover=t.one_way_turnover.mean() if strategy!='market' else np.nan))
    pd.DataFrame(periods).to_csv(OUT/'subperiod_performance.csv',index=False)
    years=[]
    for (strategy,year),g in monthly.groupby(['strategy',monthly.date.dt.year]):
        for cost in [0,25]:years.append(dict(strategy=strategy,year=int(year),cost_bps=cost,annual_return=(1+g[f'net_return_{cost}bps']).prod()-1))
    pd.DataFrame(years).to_csv(OUT/'calendar_year_returns.csv',index=False)
    attr=selections[selections.strategy.isin(['A','B'])][['strategy',*KEYS,'future_industry_return_3m','target_outperformance']].copy()
    attr['gross_quarterly_contribution']=contribution(attr.future_industry_return_3m)
    sums=attr.groupby(['strategy','decision_date']).gross_quarterly_contribution.sum()
    expected=quarterly[quarterly.strategy.isin(['A','B'])].set_index(['strategy','decision_date']).gross_return.reindex(sums.index)
    np.testing.assert_allclose(sums,expected,atol=2e-12,rtol=0)
    attr.to_csv(OUT/'industry_return_attribution.csv',index=False)
    totals=attr.groupby(['industry','strategy']).gross_quarterly_contribution.sum().unstack(fill_value=0)
    totals['B_minus_A_arithmetic_contribution']=totals.B-totals.A
    counts=attr.groupby(['industry','strategy']).size().unstack(fill_value=0).add_prefix('selection_count_')
    totals.join(counts).sort_values('B_minus_A_arithmetic_contribution',ascending=False).to_csv(OUT/'industry_attribution_summary.csv')
    selected_stats=[]
    for strategy in ['A','B']:
        p=panel.copy();keys=set(map(tuple,attr[attr.strategy==strategy][KEYS].to_numpy()))
        p['selected']=[tuple(row) in keys for row in p[KEYS].to_numpy()]
        for (selected,outperformed),g in p.groupby(['selected','target_outperformance']):
            selected_stats.append(dict(strategy=strategy,selected=bool(selected),outperformed=bool(outperformed),observations=len(g),mean_realized_return=g.future_industry_return_3m.mean(),mean_market_excess=(g.future_industry_return_3m-g.future_market_return_3m).mean()))
    pd.DataFrame(selected_stats).to_csv(OUT/'selected_rejected_outcomes.csv',index=False)
    dates=pd.to_datetime(['2014-12-31','2019-12-31','2021-12-31'])
    scores=pd.read_csv(PRIOR/'quarterly_scores.csv',parse_dates=['decision_date'])
    explain=scores[scores.strategy.isin(['A','B','F'])&scores.decision_date.isin(dates)].copy()
    explain.to_csv(OUT/'shortlist_explanations.csv',index=False)
    outcomes=explain[explain.selected].merge(panel[KEYS+['future_industry_return_3m','target_volatility_3m']],on=KEYS,validate='many_to_one')
    outcomes.to_csv(OUT/'shortlist_outcomes.csv',index=False)
    overlap=[]
    for date in dates:
        for left,right in [('B','A'),('F','B'),('F','A')]:
            l=set(explain[(explain.decision_date==date)&(explain.strategy==left)&explain.selected].industry)
            r=set(explain[(explain.decision_date==date)&(explain.strategy==right)&explain.selected].industry)
            overlap.append(dict(decision_date=date,comparison=f'{left}-{right}',overlap=', '.join(sorted(l&r)),entered=', '.join(sorted(l-r)),left=', '.join(sorted(r-l))))
    pd.DataFrame(overlap).to_csv(OUT/'shortlist_overlap.csv',index=False)
    model=joblib.load(ROOT/'results/opportunity/models/logistic_regression.joblib')
    data=panel[panel.decision_date.isin(dates)].sort_values(KEYS);terms,intercept,decisions=logit_decomposition(model,data)
    feature_names=model.named_steps['preprocess'].get_feature_names_out();rows=[]
    for i,row in enumerate(data.itertuples()):
        for name,value in zip(feature_names,terms[i]):rows.append(dict(decision_date=row.decision_date,industry=row.industry,feature=name,contribution=value))
        rows.append(dict(decision_date=row.decision_date,industry=row.industry,feature='intercept',contribution=intercept))
    pd.DataFrame(rows).to_csv(OUT/'logistic_feature_contributions.csv',index=False)
    cutoff=explain[explain.strategy.eq('B') & explain['rank'].between(4,7)].copy()
    cutoff=cutoff.merge(pd.DataFrame({'decision_date':data.decision_date,'industry':data.industry,'logit':decisions}),on=KEYS,validate='one_to_one')
    cutoff.to_csv(OUT/'logistic_cutoff_examples.csv',index=False)
    write_json(OUT/'analysis_validation.json',dict(attribution_reconciled=True,logits_reconciled=True,existing_cost_returns_reconciled=True,quarter_count=44,bootstrap_repetitions=10000,seed=42,method='Overlapping noncircular moving blocks, trim to 44 quarters; retain three months per quarter; costs and hit counts resampled as realized, no hypothetical new trading on block joins'))


if __name__=='__main__':main()
