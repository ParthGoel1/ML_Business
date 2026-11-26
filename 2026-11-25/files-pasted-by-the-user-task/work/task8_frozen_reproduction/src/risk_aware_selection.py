"""Frozen-model percentile selection with validation-only risk-weight choice."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from train_opportunity_models import sha256,utc_now,write_json,load_manifest,model_matrix,predict_matrix
from train_risk_models import load,partition,fit,forecast
from backtest import load_inputs,run_backtest
from evaluation import investment_metrics,verify_accounting
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/risk_aware'
KEYS=['decision_date','industry']
INPUTS=['momentum_6m','predicted_probability','volatility_63d','predicted_volatility']
STRATEGIES={'A':('momentum_6m',None),'B':('predicted_probability',None),
'C':('momentum_6m','volatility_63d'),'D':('predicted_probability','volatility_63d'),
'E':('momentum_6m','predicted_volatility'),'F':('predicted_probability','predicted_volatility')}
OUTCOMES=['future_industry_return_3m','future_market_return_3m','target_outperformance','target_volatility_3m']


def align(opportunity,risk,historical,quarters):
    frames=[opportunity[KEYS+['predicted_probability']],risk[KEYS+['predicted_volatility']],historical[KEYS+['momentum_6m','volatility_63d']]]
    for frame in frames:
        if frame.duplicated(KEYS).any(): raise ValueError('Duplicate keys')
    keys=[set(map(tuple,f[KEYS].to_numpy())) for f in frames]
    if not keys[0]==keys[1]==keys[2]: raise ValueError('Forecast keys do not align one-to-one')
    merged=frames[0].merge(frames[1],on=KEYS,validate='one_to_one').merge(frames[2],on=KEYS,validate='one_to_one')
    if merged.decision_date.nunique()!=quarters or not merged.groupby('decision_date').size().eq(49).all(): raise ValueError('Need complete 49-industry universes')
    if not np.isfinite(merged[INPUTS]).all().all() or not merged.predicted_probability.between(0,1).all() or (merged[['predicted_volatility','volatility_63d']]<=0).any().any(): raise ValueError('Invalid decision values')
    return merged.sort_values(KEYS).reset_index(drop=True)


def percentile(values,ascending=True):
    if len(values)<2: raise ValueError('Need at least two candidates')
    return (values.rank(method='average',ascending=ascending)-1)/(len(values)-1)


def score(frame,weight):
    if not 0<=weight<=1: raise ValueError('Invalid lambda')
    rows=[]
    # Explicit projection prevents future metadata from entering scores.
    data=frame[KEYS+INPUTS].copy()
    if data.duplicated(KEYS).any() or not data.groupby('decision_date').size().eq(49).all(): raise ValueError('Incomplete/duplicate universe')
    if not np.isfinite(data[INPUTS]).all().all(): raise ValueError('Invalid scoring inputs')
    for strategy,(opportunity,risk) in STRATEGIES.items():
        result=data.copy(); result['strategy']=strategy
        result['opportunity_percentile']=result.groupby('decision_date')[opportunity].transform(percentile)
        result['risk_attractiveness_percentile']=result.groupby('decision_date')[risk].transform(lambda x:percentile(x,False)) if risk else 0.
        effective=weight if risk else 0.
        result['risk_weight']=effective
        result['combined_score']=(1-effective)*result.opportunity_percentile+effective*result.risk_attractiveness_percentile
        result=result.sort_values(['decision_date','combined_score','industry'],ascending=[True,False,True])
        result['rank']=result.groupby('decision_date').cumcount()+1; result['selected']=result['rank']<=5
        rows.append(result)
    return pd.concat(rows,ignore_index=True)


def simulate(scores,start,end):
    allocations={}
    for strategy,g in scores[scores.selected & scores.strategy.ne('A')].groupby('strategy'):
        allocations[strategy]={date:pd.Series(.2,index=q.industry) for date,q in g.groupby('decision_date')}
    industries,factors=load_inputs()
    outputs=run_backtest(industries,factors,{'start':start,'end':end,'cost_bps':[0,10,25]},additional_allocations=allocations)
    for frame in outputs.values():
        if 'strategy' in frame: frame['strategy']=frame.strategy.replace({'momentum':'A'})
    verify_accounting(outputs['monthly_portfolio_returns'],outputs['quarterly_portfolio_returns'],outputs['portfolio_weights'])
    original=outputs['quarterly_selections']
    actual=scores[scores.selected & scores.strategy.eq('A')]
    assert set(map(tuple,original[KEYS].to_numpy()))==set(map(tuple,actual[KEYS].to_numpy()))
    return outputs


def summarize(outputs,scores,outcomes):
    selected=scores[scores.selected].merge(outcomes[KEYS+OUTCOMES],on=KEYS,validate='many_to_one')
    comparisons=[]
    for strategy,g in selected.groupby('strategy'):
        previous=None
        for date,q in g.groupby('decision_date'):
            names=set(q.industry)
            comparisons.append(dict(strategy=strategy,decision_date=date,precision_at_5=q.target_outperformance.mean(),
                predicted_industry_volatility=q.predicted_volatility.mean(),realized_industry_volatility=q.target_volatility_3m.mean(),
                shortlist_overlap=len(names&previous) if previous is not None else np.nan,industries=', '.join(q.sort_values('rank').industry)))
            previous=names
    comparison=pd.DataFrame(comparisons); metrics=[]
    for strategy,g in outputs['monthly_portfolio_returns'].groupby('strategy'):
        q=outputs['quarterly_portfolio_returns'].query('strategy==@strategy'); trade=outputs['turnover'].query('strategy==@strategy')
        c=comparison.query('strategy==@strategy')
        for cost in [0,10,25]:
            column='gross_return' if cost==0 else f'net_return_{cost}bps'
            metrics.append(dict(strategy=strategy,cost_bps=cost,**investment_metrics(g[column],g.risk_free_rate,12),
                precision_at_5=c.precision_at_5.mean(),quarterly_market_outperformance=(q[column]>q.market_return+1e-12).mean(),
                average_quarterly_excess_return=(q[column]-q.market_return).mean(),average_quarterly_rf_excess_return=(q[column]-q.risk_free_rate).mean(),
                average_quarterly_turnover=trade.one_way_turnover.mean() if strategy!='market' else np.nan,
                shortlist_overlap=c.shortlist_overlap.mean(),predicted_industry_volatility=c.predicted_industry_volatility.mean(),
                realized_industry_volatility=c.realized_industry_volatility.mean()))
    return pd.DataFrame(metrics),selected,comparison


def validation_inputs():
    data=partition(load(True),['validation'])
    lrpath=ROOT/'results/opportunity/models/logistic_regression_train_only.joblib'
    lr=joblib.load(lrpath)
    assert lr.fit_audit_['splits']==['train'] and lr.fit_audit_['last_target_date']<='2009-12-31'
    probability=predict_matrix(lr,model_matrix(data,lr.opportunity_features_,load_manifest()))
    opportunity=data[KEYS].assign(predicted_probability=probability)
    old=pd.read_csv(ROOT/'results/opportunity/validation_predictions.csv',parse_dates=['decision_date']).query("model_id=='logistic_regression'")
    check=opportunity.merge(old[KEYS+['predicted_probability']],on=KEYS,validate='one_to_one')
    np.testing.assert_allclose(check.predicted_probability_x,check.predicted_probability_y,atol=1e-14)
    config=json.loads((ROOT/'results/risk/selected_model_configs.json').read_text())
    chosen=next(c for c in config['configurations'] if c['id']==config['preferred'])
    # Task 5 saved predictions but not the training-only pipeline. Reconstruct just its selected configuration to verify provenance.
    training=partition(load(),['train']); risk_model=fit(chosen,training,['train'])
    predicted=forecast(chosen,risk_model,data)
    risk=data[KEYS].assign(predicted_volatility=predicted)
    old=pd.read_csv(ROOT/'results/risk/validation_predictions.csv',parse_dates=['decision_date'])
    old=old[old.model==chosen['id']]
    check=risk.merge(old[KEYS+['predicted_volatility']],on=KEYS,validate='one_to_one')
    np.testing.assert_allclose(check.predicted_volatility_x,check.predicted_volatility_y,atol=1e-12,rtol=0)
    joblib.dump(risk_model,OUT/'risk_train_only.joblib')
    write_json(OUT/'validation_prediction_provenance.json',{'lr_fit':lr.fit_audit_,'risk_fit':risk_model.fit_audit_,
        'saved_validation_predictions_reproduced':True,'no_hyperparameter_search':True,'lr_pipeline_sha256':sha256(lrpath)})
    merged=align(opportunity,risk,data,20); merged.to_csv(OUT/'validation_predictions.csv',index=False)
    return merged,data


def choose(results):
    means=results[results.strategy.isin(list('CDEF')) & results.risk_weight.gt(0)].groupby('risk_weight').sharpe_ratio.mean()
    if not np.isfinite(means).all(): raise ValueError('Undefined selection Sharpe')
    return float(means.reset_index().sort_values(['sharpe_ratio','risk_weight'],ascending=[False,True]).risk_weight.iloc[0])


def validate():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/'data/processed/industry_ml_quarterly.csv',ROOT/'data/processed/industry_returns_monthly.csv',ROOT/'data/processed/market_factors_monthly.csv',ROOT/'results/opportunity/evaluation_predictions.csv',ROOT/'results/risk/preferred_risk_forecasts.csv',ROOT/'results/opportunity/selected_model_configs.json',ROOT/'results/risk/selected_model_configs.json']
    config=dict(recorded_utc=utc_now(),lambda_values=[.1,.25,.5,.75],reference_lambda=0,
        selection='Mean net monthly Sharpe across C-F at 25 bps in validation; ties prefer smaller lambda',
        validation=['2010-01','2014-12'],evaluation=['2015-01','2025-12'],strategies=STRATEGIES,
        examples=['2014-12-31','2019-12-31','2021-12-31'],input_sha256={str(p.relative_to(ROOT)):sha256(p) for p in paths})
    write_json(OUT/'experiment_config.json',config)
    inputs,outcomes=validation_inputs(); rows=[]
    for weight in [0,*config['lambda_values']]:
        scores=score(inputs,weight); outputs=simulate(scores,'2010-01','2014-12')
        performance,_,_=summarize(outputs,scores,outcomes)
        row=performance[performance.cost_bps==25].copy(); row['risk_weight']=weight; rows.append(row)
    results=pd.concat(rows); results.to_csv(OUT/'validation_risk_weight_results.csv',index=False)
    selected=choose(results)
    write_json(OUT/'selected_risk_weight.json',dict(selected_utc=utc_now(),risk_weight=selected,selection=config['selection'],experiment_sha256=sha256(OUT/'experiment_config.json')))
    print(results[results.strategy.isin(list('CDEF'))].groupby('risk_weight').sharpe_ratio.mean()); print('LOCKED',selected)


def evaluate():
    config=json.loads((OUT/'experiment_config.json').read_text()); chosen=json.loads((OUT/'selected_risk_weight.json').read_text())
    assert chosen['experiment_sha256']==sha256(OUT/'experiment_config.json')
    for name,value in config['input_sha256'].items(): assert sha256(ROOT/name)==value
    data=partition(load(True),['historical_evaluation'])
    opportunity=pd.read_csv(ROOT/'results/opportunity/evaluation_predictions.csv',parse_dates=['decision_date']).query("model_id=='logistic_regression'")
    risk=pd.read_csv(ROOT/'results/risk/preferred_risk_forecasts.csv',parse_dates=['decision_date'])
    inputs=align(opportunity,risk,data,44); inputs.to_csv(OUT/'merged_predictions.csv',index=False)
    scores=score(inputs,chosen['risk_weight']); outputs=simulate(scores,'2015-01','2025-12')
    performance,selected,comparison=summarize(outputs,scores,data)
    for name in ['monthly_portfolio_returns','quarterly_portfolio_returns','portfolio_weights','turnover']: outputs[name].to_csv(OUT/f'{name}.csv',index=False)
    for name,frame in [('quarterly_scores',scores),('quarterly_selections',selected),('quarterly_selection_comparison',comparison),('portfolio_performance',performance)]: frame.to_csv(OUT/f'{name}.csv',index=False)
    previous=pd.read_csv(ROOT/'results/opportunity/monthly_portfolio_returns.csv',parse_dates=['date'])
    for strategy,reference in [('A','momentum'),('B','logistic_regression')]:
        left=outputs['monthly_portfolio_returns'].query('strategy==@strategy').sort_values('date')
        right=previous.query('strategy==@reference').sort_values('date')
        np.testing.assert_allclose(left[['gross_return','net_return_10bps','net_return_25bps']],right[['gross_return','net_return_10bps','net_return_25bps']],atol=2e-12,rtol=0)
    examples=scores[scores.decision_date.isin(pd.to_datetime(config['examples']))].merge(data[KEYS+OUTCOMES],on=KEYS,validate='many_to_one')
    examples['opportunity_only_selected']=False
    explanations=[]
    for row in examples.itertuples():
        reference='A' if row.strategy in 'ACE' else 'B'
        baseline=examples[(examples.strategy==reference)&(examples.decision_date==row.decision_date)&examples.selected]
        was_selected=row.industry in set(baseline.industry)
        cutoff=examples[(examples.strategy==row.strategy)&(examples.decision_date==row.decision_date)&examples.selected].sort_values('rank').iloc[-1]
        change='retained' if row.selected and was_selected else 'entered' if row.selected else 'left' if was_selected else 'rejected'
        explanations.append((was_selected,change,f'{change}: opportunity percentile {row.opportunity_percentile:.4f}, risk attractiveness {row.risk_attractiveness_percentile:.4f}, lambda {row.risk_weight:.2f}, score {row.combined_score:.4f}; fifth-place score {cutoff.combined_score:.4f} ({cutoff.industry}); exact score ties use ascending industry.'))
    examples[['opportunity_only_selected','shortlist_change','decision_explanation']]=pd.DataFrame(explanations,index=examples.index)
    examples.to_csv(OUT/'worked_shortlist_examples.csv',index=False)
    stress=[]
    for strategy,g in outputs['quarterly_portfolio_returns'].groupby('strategy'):
        for period,mask in [('2020Q1',g.date.eq('2020-03-31')),('2022',g.date.dt.year.eq(2022)),('remaining',~g.date.eq('2020-03-31') & g.date.dt.year.ne(2022))]:
            q=g[mask]
            stress.append(dict(strategy=strategy,period=period,quarters=len(q),gross_return=float((1+q.gross_return).prod()-1),net_return_25bps=float((1+q.net_return_25bps).prod()-1),mean_quarterly_market_excess=float((q.gross_return-q.market_return).mean())))
    pd.DataFrame(stress).to_csv(OUT/'stress_period_results.csv',index=False)
    write_json(OUT/'evaluation_audit.json',dict(evaluated_utc=utc_now(),rows=2156,quarters=44,industry_count=49,task4_A_B_reconciled=True,risk_weight=chosen['risk_weight'],accounting_verified=True))
    print(performance[performance.cost_bps==0].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['validate','evaluate'],required=True)
    args=parser.parse_args(); validate() if args.stage=='validate' else evaluate()
