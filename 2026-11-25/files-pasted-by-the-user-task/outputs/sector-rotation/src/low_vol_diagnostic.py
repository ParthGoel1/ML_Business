"""Post-evaluation exploratory low-volatility comparison; no fitting or selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from risk_aware_selection import align, score, summarize, KEYS
from backtest import load_inputs, run_backtest
from evaluation import verify_accounting
from train_opportunity_models import sha256
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/diagnostic_low_volatility'
LABELS={'low_vol_historical':'Historical risk only','low_vol_predicted':'Forecast risk only','C':'Momentum + historical risk','D':'LR + historical risk','E':'Momentum + forecast risk','F':'LR + forecast risk'}


def risk_only_scores(inputs):
    """Use existing percentile/tie rules; opportunity has exactly zero weight."""
    scored=score(inputs,1.0)
    # C=D and E=F at lambda=1: retain one copy of each unique strategy.
    result=scored[scored.strategy.isin(['C','E'])].copy()
    result['strategy']=result.strategy.map({'C':'low_vol_historical','E':'low_vol_predicted'})
    return result


def overlaps(selected,reference):
    rows=[]
    for (strategy,date),g in selected.groupby(['strategy','decision_date']):
        for other,h in reference[reference.decision_date.eq(date)].groupby('strategy'):
            common=len(set(g.industry)&set(h.industry))
            rows.append(dict(strategy=strategy,comparison=other,decision_date=date,common_holdings=common,overlap_fraction=common/5,identical_shortlist=common==5))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((ROOT/'results/risk_aware/experiment_config.json').read_text())
    for path,digest in config['input_sha256'].items():
        if sha256(ROOT/path)!=digest:raise ValueError('Frozen input changed: '+path)
    chosen=json.loads((ROOT/'results/risk_aware/selected_risk_weight.json').read_text())
    assert chosen['risk_weight']==.75
    panel=pd.read_csv(ROOT/'data/processed/industry_ml_quarterly.csv',parse_dates=['decision_date'])
    opportunity=pd.read_csv(ROOT/'results/opportunity/evaluation_predictions.csv',parse_dates=['decision_date']).query("model_id=='logistic_regression'")
    risk=pd.read_csv(ROOT/'results/risk/preferred_risk_forecasts.csv',parse_dates=['decision_date'])
    historical=panel[panel.decision_date.isin(opportunity.decision_date)]
    inputs=align(opportunity,risk,historical,44)
    scored=risk_only_scores(inputs)
    allocations={s:{date:pd.Series(.2,index=g.industry) for date,g in frame.groupby('decision_date')} for s,frame in scored[scored.selected].groupby('strategy')}
    industry,factors=load_inputs()
    outputs=run_backtest(industry,factors,{'start':'2015-01','end':'2025-12','cost_bps':[0,10,25]},additional_allocations=allocations)
    for name,frame in outputs.items():
        if 'strategy' in frame:outputs[name]=frame[frame.strategy.isin(allocations)].copy()
    verify_accounting(outputs['monthly_portfolio_returns'],outputs['quarterly_portfolio_returns'],outputs['portfolio_weights'])
    metrics,selected,quarter_summary=summarize(outputs,scored,historical)
    assert outputs['monthly_portfolio_returns'].groupby('strategy').size().eq(132).all()
    assert selected.groupby(['strategy','decision_date']).size().eq(5).all()
    original=pd.read_csv(ROOT/'results/risk_aware/portfolio_performance.csv').query("strategy in ['C','D','E','F']")
    combined=pd.concat([original,metrics],ignore_index=True)
    combined['label']=combined.strategy.map(LABELS)
    combined['interpretation']='Exploratory post-evaluation diagnostic; C–F results remain frozen'
    reference=pd.read_csv(ROOT/'results/risk_aware/quarterly_selections.csv',parse_dates=['decision_date']).query("strategy in ['C','D','E','F']")
    overlap=overlaps(selected,reference)
    aggregate=overlap.groupby(['strategy','comparison']).agg(mean_common_holdings=('common_holdings','mean'),mean_overlap_fraction=('overlap_fraction','mean'),identical_quarters=('identical_shortlist','sum'),quarters=('decision_date','size')).reset_index()
    comparison=[]
    for s in LABELS:
        gross=combined[combined.strategy.eq(s)&combined.cost_bps.eq(0)].iloc[0]
        net=combined[combined.strategy.eq(s)&combined.cost_bps.eq(25)].iloc[0]
        comparison.append(dict(strategy=s,label=LABELS[s],gross_cagr=gross.cagr,net_cagr_25bps=net.cagr,annualized_volatility=gross.annualized_volatility,gross_sharpe=gross.sharpe_ratio,net_sharpe_25bps=net.sharpe_ratio,maximum_drawdown=gross.maximum_drawdown,net_maximum_drawdown_25bps=net.maximum_drawdown,average_turnover=gross.average_quarterly_turnover,precision_at_5=gross.precision_at_5))
    compact=pd.DataFrame(comparison)
    pairs=[]
    for left,right in [('C','low_vol_historical'),('D','low_vol_historical'),('E','low_vol_predicted'),('F','low_vol_predicted'),('low_vol_predicted','low_vol_historical')]:
        a=compact.set_index('strategy').loc[left];b=compact.set_index('strategy').loc[right]
        pairs.append(dict(comparison=left+' minus '+right,**{c:a[c]-b[c] for c in compact.columns if c not in ['strategy','label']}))
    for name,frame in [('performance',combined),('comparison',compact),('paired_metric_differences',pd.DataFrame(pairs)),('rankings',scored),('selections',selected),('quarterly_selection_summary',quarter_summary),('shortlist_overlap_by_quarter',overlap),('shortlist_overlap_summary',aggregate),*[(n,outputs[n]) for n in ['monthly_portfolio_returns','quarterly_portfolio_returns','turnover','portfolio_weights']]]:frame.to_csv(OUT/f'{name}.csv',index=False)
    audit=dict(status='Exploratory: proposed after inspecting historical evaluation results',evaluation=['2015-01','2025-12'],decision_dates=44,industries_per_date=49,holdings=5,risk_only_lambda=1,original_selected_lambda=chosen['risk_weight'],model=risk.model.unique().tolist(),models_retrained=False,tie_break='industry identifier ascending after average-percentile risk ranking',input_sha256=config['input_sha256'],accounting='Existing quarterly equal-weight formation, monthly drift, cash-start turnover, multiplicative first-month costs',excluded_observations=0)
    (OUT/'diagnostic_config.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(compact.to_string(index=False));print(aggregate.to_string(index=False))

if __name__=='__main__':main()
