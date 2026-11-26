"""Predeclared risk forecasting; selection and frozen evaluation are separate stages."""
import argparse
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
from target_engineering import PARTITIONS
from train_opportunity_models import sha256, utc_now, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/risk'
TARGET = 'target_volatility_3m'
VOL = ['volatility_21d', 'volatility_63d', 'volatility_252d']
KEYS = ['decision_date', 'industry']


def manifest():
    return json.loads((ROOT / 'results/features/feature_manifest.json').read_text())


def positive(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Volatility/variance must be finite and strictly positive; no replacement allowed')
    return values


def matrix(frame, features):
    contract = manifest()
    if len(features) != len(set(features)) or not set(features) <= set(contract['risk_features']) or set(features) & set(contract['prohibited_model_inputs']):
        raise ValueError('Prohibited or invalid risk feature contract')
    X = frame[features].copy()
    numeric = [f for f in features if f != 'industry']
    if X.isna().any().any() or not np.isfinite(X[numeric]).all().all():
        raise ValueError('Invalid features; no imputation')
    for column in set(features) & set(VOL):
        positive(X[column])
    return X


def partition(frame, splits):
    if not set(splits) <= set(PARTITIONS):
        raise ValueError('Unknown split')
    data = frame[frame.eligible_risk & frame.split.isin(splits)].copy()
    for split in splits:
        selected = data[data.split == split]
        lo, hi = PARTITIONS[split]
        if not ((selected.target_start_date >= lo) & (selected.target_end_date <= hi)).all():
            raise ValueError('Target crosses partition boundary')
    if data.duplicated(KEYS).any():
        raise ValueError('Duplicate keys')
    positive(data[TARGET])
    matrix(data, manifest()['risk_features'])
    return data.sort_values(KEYS).reset_index(drop=True)


def load(quarterly=False):
    name = 'industry_ml_quarterly.csv' if quarterly else 'industry_ml_panel.csv'
    return pd.read_csv(ROOT/'data/processed'/name, parse_dates=['decision_date','target_start_date','target_end_date'])


def candidates():
    rows = [{'id': 'persistence_63d', 'family': 'persistence', 'features': [VOL[1]], 'parameters': {}},
            {'id': 'persistence_252d', 'family': 'persistence', 'features': [VOL[2]], 'parameters': {}}]
    for alpha in [None, .1, 1., 10.]:
        rows.append({'id': 'har_ols' if alpha is None else f'har_ridge_{alpha:g}', 'family':'har', 'features':VOL,
                     'parameters': {} if alpha is None else {'alpha':alpha}, 'ridge':alpha is not None})
    for group, features in [('A', VOL), ('B', manifest()['risk_features'])]:
        for depth, count, rate in itertools.product([2,3], [100,200], [.03,.05]):
            rows.append({'id':f'xgb_{group}_d{depth}_n{count}_lr{rate}', 'family':'xgboost', 'group':group, 'features':features,
                         'parameters':dict(objective='reg:squarederror',random_state=42,max_depth=depth,n_estimators=count,
                             learning_rate=rate,min_child_weight=10,subsample=.8,colsample_bytree=.8,reg_lambda=5.,
                             reg_alpha=0.,gamma=0.,tree_method='hist',device='cpu',n_jobs=1,max_bin=256,verbosity=0)})
    return rows


def fit(config, data, permitted):
    if not set(permitted) <= {'train','validation'} or not data.split.isin(permitted).all():
        raise ValueError('Evaluation rows prohibited for fitting')
    checked = partition(data, permitted)
    if len(checked) != len(data) or checked.empty:
        raise ValueError('Ineligible fitting rows')
    features = config['features']
    X = matrix(checked, features)
    if config['family'] == 'har':
        steps = [('log', FunctionTransformer(np.log, feature_names_out='one-to-one'))]
        if config['ridge']:
            steps.append(('scale', StandardScaler()))
        steps.append(('regressor', Ridge(**config['parameters']) if config['ridge'] else LinearRegression()))
    else:
        transformers = [('numeric','passthrough',[f for f in features if f!='industry'])]
        if 'industry' in features:
            transformers.append(('industry',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['industry']))
        steps = [('preprocess',ColumnTransformer(transformers, remainder='drop')),
                 ('regressor',XGBRegressor(**config['parameters']))]
    model = Pipeline(steps).fit(X, np.log(positive(checked[TARGET])))
    model.risk_features_ = features
    model.fit_audit_ = {'rows':len(checked),'splits':sorted(checked.split.unique()),
                        'last_target_date':str(checked.target_end_date.max().date()),
                        'feature_order':features,'fit_data_sha256':hashlib.sha256(checked[[*KEYS,*[f for f in features if f!='industry'],TARGET]].to_csv(index=False).encode()).hexdigest()}
    return model


def forecast(config, model, frame):
    X = matrix(frame, config['features'])
    if config['family']=='persistence':
        return positive(X.iloc[:,0]).copy()
    if list(X.columns)!=model.risk_features_:
        raise ValueError('Feature order differs from frozen model')
    return positive(np.exp(model.predict(X)))


def ranked(frame, predicted, name):
    result = frame[KEYS].copy()
    result['model'] = name
    result['predicted_volatility'] = positive(predicted)
    if result.duplicated(KEYS).any() or not result.groupby('decision_date').size().eq(49).all():
        raise ValueError('Need exactly 49 unique industries per quarter')
    result = result.sort_values(['decision_date','predicted_volatility','industry'])
    result['predicted_risk_rank'] = result.groupby('decision_date').cumcount()+1
    # Outcomes are attached only after forecasting and predicted ranking.
    result = result.merge(frame[[*KEYS,TARGET,'target_end_date']], on=KEYS,validate='one_to_one').rename(columns={TARGET:'actual_volatility'})
    result = result.sort_values(['decision_date','actual_volatility','industry'])
    result['actual_risk_rank'] = result.groupby('decision_date').cumcount()+1
    result['prediction_error'] = result.predicted_volatility-result.actual_volatility
    return result.sort_values(KEYS).reset_index(drop=True)


def metrics(frame):
    actual = positive(frame.actual_volatility)
    pred = positive(frame.predicted_volatility)
    error = pred-actual
    actual_variance, predicted_variance = positive(actual**2), positive(pred**2)
    ratio = positive(actual_variance/predicted_variance)
    denominator = np.sum((actual-actual.mean())**2)
    correlations = [spearmanr(g.predicted_volatility,g.actual_volatility).statistic
                    if g.predicted_volatility.nunique()>1 and g.actual_volatility.nunique()>1 else np.nan
                    for _,g in frame.groupby('decision_date')]
    mae, rmse = float(np.abs(error).mean()), float(np.sqrt(np.mean(error**2)))
    return dict(observations=len(frame),mae=mae,rmse=rmse,mae_percentage_points=100*mae,rmse_percentage_points=100*rmse,
                r_squared=float(1-np.sum(error**2)/denominator) if denominator>0 else np.nan,
                mean_prediction_error=float(error.mean()),median_absolute_error=float(np.median(abs(error))),
                mean_quarterly_spearman=float(np.nanmean(correlations)) if np.isfinite(correlations).any() else np.nan,
                undefined_spearman_quarters=int(np.isnan(correlations).sum()),
                pooled_pearson=float(np.corrcoef(actual,pred)[0,1]) if np.std(actual)>0 and np.std(pred)>0 else np.nan,
                qlike=float(np.mean(ratio-np.log(ratio)-1)))


def train():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'models').mkdir(exist_ok=True)
    grid = candidates()
    config = dict(recorded_before_training_utc=utc_now(),candidates=grid,seed=42,
                  selection='Lowest validation original-scale MAE, then RMSE, then identifier',
                  versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','xgboost','joblib','scipy']},
                  input_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [ROOT/'data/processed/industry_ml_panel.csv',ROOT/'data/processed/industry_ml_quarterly.csv',ROOT/'results/features/feature_manifest.json']},
                  examples=[['2014-12-31','Banks'],['2019-12-31','Oil'],['2021-12-31','Softw']],
                  representative_industries=['Banks','Oil','Softw'],stress_periods=['2020Q1','2022Q1-2022Q4','remaining'],
                  log_policy='Fail on nonpositive or nonfinite values; no clipping, imputation or retransformation bias correction')
    write_json(OUT/'experiment_config.json',config)
    monthly=load(); development=partition(monthly,['train']); validation=partition(load(True),['validation'])
    assert len(development)==11613 and len(validation)==980
    rows, fitted, predictions = [], {}, {}
    for c in grid:
        model=None if c['family']=='persistence' else fit(c,development,['train'])
        pred=ranked(validation,forecast(c,model,validation),c['id'])
        rows.append(dict(model=c['id'],family=c['family'],group=c.get('group',''),**metrics(pred)))
        fitted[c['id']],predictions[c['id']]=model,pred
        print(c['id'],rows[-1]['mae'],flush=True)
    experiments=pd.DataFrame(rows).sort_values(['mae','rmse','model'])
    experiments.to_csv(OUT/'validation_experiments.csv',index=False)
    selected={family:experiments[experiments.family==family].model.iloc[0] for family in ['har','xgboost']}
    ids=['persistence_63d','persistence_252d',*selected.values()]
    selection=dict(selected_before_evaluation_utc=utc_now(),preferred=experiments.model.iloc[0],selected=selected,
                   configurations=[c for c in grid if c['id'] in ids],experiment_sha256=sha256(OUT/'experiment_config.json'))
    write_json(OUT/'selected_model_configs.json',selection)
    final=partition(monthly,['train','validation']); assert len(final)==14455
    audits={}; importance=[]
    for c in selection['configurations']:
        if c['family']=='persistence': continue
        model=fit(c,final,['train','validation']); path=OUT/'models'/f"{c['id']}.joblib"
        joblib.dump(model,path)
        np.testing.assert_array_equal(forecast(c,model,validation),forecast(c,joblib.load(path),validation))
        audits[c['id']]={**model.fit_audit_,'model_sha256':sha256(path)}
        reg=model.named_steps['regressor']
        if c['family']=='har':
            coef=reg.coef_.copy(); intercept=float(reg.intercept_)
            if c['ridge']:
                scaler=model.named_steps['scale']; coef=coef/scaler.scale_; intercept-=float(coef@scaler.mean_)
            for feature,value in zip(['intercept',*VOL],[intercept,*coef]):
                importance.append(dict(model=c['id'],kind='unstandardized_log_coefficient',feature=feature,value=float(value)))
        else:
            names=model.named_steps['preprocess'].get_feature_names_out()
            for name,value in zip(names,reg.feature_importances_):
                importance.append(dict(model=c['id'],kind='encoded_gain',feature=name,value=float(value)))
    pd.DataFrame(importance).to_csv(OUT/'feature_importance.csv',index=False)
    pd.concat([predictions[name] for name in ids]).to_csv(OUT/'validation_predictions.csv',index=False)
    experiments[experiments.model.isin(ids)].assign(partition='validation').to_csv(OUT/'regression_metrics.csv',index=False)
    write_json(OUT/'model_provenance.json',dict(frozen_utc=utc_now(),models=audits,selection_sha256=sha256(OUT/'selected_model_configs.json')))
    print('LOCKED',selection['preferred'],selected,flush=True)


def evaluate():
    config=json.loads((OUT/'experiment_config.json').read_text()); selection=json.loads((OUT/'selected_model_configs.json').read_text())
    provenance=json.loads((OUT/'model_provenance.json').read_text())
    assert selection['experiment_sha256']==sha256(OUT/'experiment_config.json')
    assert provenance['selection_sha256']==sha256(OUT/'selected_model_configs.json')
    for name,value in config['input_sha256'].items(): assert sha256(ROOT/name)==value
    data=partition(load(True),['historical_evaluation']); assert len(data)==2156 and data.decision_date.nunique()==44
    predictions=[]; rows=[]; rankings=[]
    for c in selection['configurations']:
        model=None
        if c['family']!='persistence':
            path=OUT/'models'/f"{c['id']}.joblib"; assert sha256(path)==provenance['models'][c['id']]['model_sha256']
            model=joblib.load(path)
        pred=ranked(data,forecast(c,model,data),c['id']); predictions.append(pred)
        rows.append(dict(model=c['id'],partition='historical_evaluation',**metrics(pred)))
        for date,g in pred.groupby('decision_date'):
            low=g[g.predicted_risk_rank<=5]; high=g[g.predicted_risk_rank>=45]
            rankings.append(dict(model=c['id'],decision_date=date,spearman=metrics(g)['mean_quarterly_spearman'],
                least_overlap=len(set(low.industry)&set(g[g.actual_risk_rank<=5].industry)),
                most_overlap=len(set(high.industry)&set(g[g.actual_risk_rank>=45].industry)),
                predicted_least_actual_volatility=low.actual_volatility.mean(),predicted_most_actual_volatility=high.actual_volatility.mean(),
                least_industries=', '.join(low.sort_values('predicted_risk_rank').industry),most_industries=', '.join(high.sort_values('predicted_risk_rank',ascending=False).industry)))
    pred=pd.concat(predictions); pred.to_csv(OUT/'evaluation_predictions.csv',index=False)
    pd.DataFrame(rankings).to_csv(OUT/'quarterly_risk_rankings.csv',index=False)
    prior=pd.read_csv(OUT/'regression_metrics.csv').query("partition=='validation'")
    pd.concat([prior,pd.DataFrame(rows)]).to_csv(OUT/'regression_metrics.csv',index=False)
    preferred=pred[pred.model==selection['preferred']]
    preferred[[*KEYS,'model','predicted_volatility','predicted_risk_rank']].to_csv(OUT/'preferred_risk_forecasts.csv',index=False)
    opportunity=pd.read_csv(ROOT/'results/opportunity/evaluation_predictions.csv').query("model_id=='logistic_regression'")
    assert set(zip(preferred.decision_date.dt.strftime('%Y-%m-%d'),preferred.industry))==set(zip(opportunity.decision_date,opportunity.industry))
    pred['stress_period']=np.select([pred.target_end_date.eq('2020-03-31'),pred.target_end_date.dt.year.eq(2022)],['COVID 2020Q1','2022 decline'],default='Remaining quarters')
    stress=[]
    for (name,period),g in pred.groupby(['model','stress_period']):
        stress.append(dict(model=name,period=period,underprediction_fraction=(g.prediction_error<0).mean(),**metrics(g)))
    pd.DataFrame(stress).to_csv(OUT/'stress_period_metrics.csv',index=False)
    outcomes=pred.drop_duplicates(KEYS).copy(); outcomes['realized_quantile']=pd.qcut(outcomes.actual_volatility,5,labels=False)+1
    quant=pred.merge(outcomes[[*KEYS,'realized_quantile']],on=KEYS,validate='many_to_one')
    pd.DataFrame([dict(model=n,realized_quantile=int(q),**metrics(g)) for (n,q),g in quant.groupby(['model','realized_quantile'])]).to_csv(OUT/'realized_quantile_metrics.csv',index=False)
    examples=pd.concat([pred[(pred.decision_date==date)&(pred.industry==industry)] for date,industry in config['examples']])
    examples.merge(data[[*KEYS,*[f for f in manifest()['risk_features'] if f!='industry']]],on=KEYS,validate='many_to_one').to_csv(OUT/'worked_examples.csv',index=False)
    write_json(OUT/'evaluation_audit.json',dict(evaluated_utc=utc_now(),preferred=selection['preferred'],rows_per_model=2156,quarters=44,merge_keys_match_opportunity=True))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['train','evaluate'],required=True)
    args=parser.parse_args()
    train() if args.stage=='train' else evaluate()
