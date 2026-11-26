"""Reproducible Task 5 figures, research report and explanatory notebook."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf
from train_risk_models import ROOT,OUT


def table(frame):
    columns=list(frame.columns)
    lines=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for row in frame.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{v:.5f}' if isinstance(v,float) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def main():
    selection=json.loads((OUT/'selected_model_configs.json').read_text())
    config=json.loads((OUT/'experiment_config.json').read_text())
    metrics=pd.read_csv(OUT/'regression_metrics.csv'); evaluation=metrics.query("partition=='historical_evaluation'")
    experiments=pd.read_csv(OUT/'validation_experiments.csv')
    pred=pd.read_csv(OUT/'evaluation_predictions.csv',parse_dates=['decision_date','target_end_date'])
    rankings=pd.read_csv(OUT/'quarterly_risk_rankings.csv',parse_dates=['decision_date'])
    stress=pd.read_csv(OUT/'stress_period_metrics.csv'); importance=pd.read_csv(OUT/'feature_importance.csv')
    examples=pd.read_csv(OUT/'worked_examples.csv')
    names=pred.model.unique(); charts=OUT/'charts'; charts.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(charts/name,dpi=140,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,7))
    ax.barh(experiments.model,100*experiments.mae); ax.invert_yaxis()
    ax.set(title='Validation MAE · all 22 approaches',xlabel='Annualized volatility error (percentage points)')
    save(fig,'01_validation_errors.png')
    fig,ax=plt.subplots(figsize=(10,4))
    evaluation.set_index('model')[['mae_percentage_points','rmse_percentage_points']].plot.bar(ax=ax,rot=15)
    ax.set(title='Historical evaluation forecast errors · 2015–2025',ylabel='Percentage points',xlabel=''); ax.legend(['MAE','RMSE'])
    save(fig,'02_evaluation_errors.png')
    fig,axes=plt.subplots(2,2,figsize=(11,9))
    for name,ax in zip(names,axes.flat):
        g=pred[pred.model==name]; maximum=max(g.actual_volatility.max(),g.predicted_volatility.max())*100
        ax.scatter(100*g.actual_volatility,100*g.predicted_volatility,s=8,alpha=.25)
        ax.plot([0,maximum],[0,maximum],'--',color='grey'); ax.set(title=name,xlabel='Actual annualized volatility (%)',ylabel='Forecast annualized volatility (%)')
    save(fig,'03_forecasts_scatter.png')
    fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True)
    for industry,ax in zip(config['representative_industries'],axes):
        g=pred[pred.industry==industry]; actual=g.drop_duplicates('decision_date').sort_values('target_end_date')
        ax.plot(actual.target_end_date,actual.actual_volatility*100,color='black',label='Actual',linewidth=2)
        for name,h in g.groupby('model'): ax.plot(h.target_end_date,h.predicted_volatility*100,label=name,alpha=.8)
        ax.set(title=industry,ylabel='Annualized volatility (%)')
    axes[0].legend(ncol=2,fontsize=8); axes[-1].set_xlabel('Outcome quarter end')
    save(fig,'04_volatility_timeseries.png')
    fig,ax=plt.subplots(figsize=(10,5))
    for name,g in pred.groupby('model'): ax.hist(g.prediction_error*100,bins=np.linspace(-100,100,81),histtype='step',label=name)
    ax.axvline(0,color='grey'); ax.set(title='Forecast residual distributions',xlabel='Forecast minus actual (percentage points)',ylabel='Observations'); ax.legend()
    save(fig,'05_residuals.png')
    fig,ax=plt.subplots(figsize=(12,4))
    for name,g in rankings.groupby('model'): ax.plot(g.decision_date,g.spearman,label=name)
    ax.set(title='Within-quarter industry risk ranking',ylabel='Spearman correlation',xlabel='Decision date'); ax.legend(ncol=2)
    save(fig,'06_ranking_correlations.png')
    fig,ax=plt.subplots(figsize=(11,5))
    (stress.pivot(index='period',columns='model',values='mean_prediction_error')*100).plot.bar(ax=ax,rot=0)
    ax.axhline(0,color='grey'); ax.set(title='Forecast bias in predefined stress periods',ylabel='Forecast minus actual (percentage points)',xlabel=''); ax.legend(fontsize=8)
    save(fig,'07_stress_bias.png')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for kind,ax in zip(['unstandardized_log_coefficient','encoded_gain'],axes):
        g=importance[(importance.kind==kind)&(importance.feature!='intercept')]
        ax.barh(g.feature,g.value); ax.set(title='HAR log-scale slopes' if kind.startswith('unstandardized') else 'XGBoost normalized gain',xlabel='Coefficient' if kind.startswith('unstandardized') else 'Gain share')
    save(fig,'08_feature_importance.png')
    rank_summary=rankings.groupby('model')[['spearman','least_overlap','most_overlap','predicted_least_actual_volatility','predicted_most_actual_volatility']].mean().reset_index()
    rank_summary.to_csv(OUT/'ranking_summary.csv',index=False)
    best_groups=experiments[experiments.family=='xgboost'].sort_values(['mae','rmse','model']).groupby('group').head(1)
    lines=['# Task 5: industry volatility forecasts',f"Validation-selected preferred approach: **{selection['preferred']}**.",
      'Twenty fitted candidates (four HAR-style and sixteen XGBoost), plus two fixed persistence baselines. Candidates fit 11,613 monthly training rows; validation uses 980 rows over 20 quarters. Selected models refit 14,455 eligible monthly train-plus-validation rows, then remain fixed over 44 evaluation quarters (2,156 rows per approach).',
      '## Selection and validation',table(experiments[['model','mae','rmse','mae_percentage_points','rmse_percentage_points']]),
      'Selection minimizes original-scale MAE, then RMSE, then identifier. Decisions and model hashes are recorded before historical evaluation. No evaluation outcome changes the selected approach.',
      'Selected configurations: '+json.dumps(selection['configurations']),
      '## Forecast errors',table(metrics[['partition','model','mae','rmse','mae_percentage_points','rmse_percentage_points','r_squared','mean_prediction_error','median_absolute_error','mean_quarterly_spearman','pooled_pearson','qlike']]),
      'Error is forecast minus actual; negative bias means underprediction. QLIKE uses strictly positive annualized variances: ratio = actual² / forecast²; loss = ratio − log(ratio) − 1. MAE 0.05 means five percentage points. Undefined quarterly Spearman correlations are excluded from their mean and counted in regression_metrics.csv; none occur for full quarterly evaluation universes in this run.',
      '## Risk-ranking diagnostics',table(rank_summary),
      'Ranks ascend from least to most volatile; ties resolve by industry identifier. Overlap counts range from zero to five. Average actual volatility in predicted bottom/top five is reported above. These are diagnostics, not investment strategies.',
      '## Predefined stress periods',table(stress[['model','period','mae_percentage_points','mean_prediction_error','underprediction_fraction']]),
      'COVID uses outcomes in 2020 Q1, 2022 decline includes all four 2022 quarters, and remaining covers 39 quarters. Negative mean errors show underprediction in the corresponding period, not proof that every quarter or industry is underestimated. realized_quantile_metrics.csv reports pooled actual-volatility quintiles as an evaluation-only descriptive diagnostic; these bins never enter model selection.',
      '## Interpretation and research questions',
      'Volatility clustering makes lagged volatility informative: persistent risk levels and cross-industry differences can be forecast even when relative return outperformance is difficult. Compare the positive volatility ranking correlations with Task 4 LR within-quarter outperformance Spearman 0.0587; these targets differ, and regression losses cannot be compared numerically with AUC or classification accuracy.',
      'HAR improves validation MAE to 5.208 percentage points versus recent persistence 5.986 and long-term persistence 6.694. XGBoost improves validation MAE further to 5.081 points. In historical evaluation HAR has MAE 5.796 versus XGBoost 5.862, recent persistence 6.788 and long-term persistence 7.199. HAR therefore slightly beats XGBoost historically; the validation-selected XGBoost remains preferred. Long-term persistence has the lowest historical QLIKE (0.4452), showing that MAE selection does not guarantee best variance loss. All approaches underestimate every industry during COVID Q1; preferred XGBoost mean bias is −47.77 points then and −5.17 points during 2022. Its ranking Spearman is 0.8244 overall, but top/bottom-five overlaps average only 3.68/2.55 industries. These results support useful but imperfect relative-risk forecasts, not dependable protection against unexpected shocks.',
      'Best XGBoost configurations by feature set: '+table(best_groups[['group','model','mae','rmse']]),
      'The three-volatility configuration wins validation; additional risk features do not improve best validation MAE. The difference is small and not a significance claim. High cross-sectional rank correlation supports relative-risk diagnostics but does not ensure accurate stress forecasts or exact five-industry selections.',
      f"Use {selection['preferred']} as the subsequent risk forecasting input because it won validation, with stress-underprediction limitations retained. preferred_risk_forecasts.csv contains only keys, selected model identifier, forecasts and forecast ranks. Its 2,156 unique keys match frozen Logistic Regression opportunity predictions; no combined investment policy is implemented.",
      '## HAR adaptation and log transformation',
      'HAR uses log historical 21/63/252-day volatility to predict log next-three-calendar-month volatility. This is a HAR-style adaptation, not an exact original HAR-RV replication. Ridge standardizes log predictors using permitted development rows only. OLS uses unstandardized logs. Exponentiating a log forecast does not generally estimate conditional arithmetic mean volatility; no smearing correction is applied. All nonpositive or nonfinite log inputs, targets, forecasts and QLIKE variances fail explicitly without silent replacement.',
      '## Interpretation of coefficients',table(importance),
      'HAR slopes are converted back to original log-predictor units; intercept is reported separately. Positive slopes raise forecast log volatility conditional on other inputs. XGBoost gain is descriptive split importance. Neither implies causation; correlated lookbacks complicate interpretation.',
      '## Three historical examples',table(examples[['decision_date','industry','model','volatility_21d','volatility_63d','volatility_252d','predicted_volatility','actual_volatility','prediction_error']]),
      'Examples (Banks at December 2014, Oil at December 2019, Softw at December 2021) and representative series were fixed before model fitting. All eight available risk inputs are retained in worked_examples.csv.',
      '## Limitations',
      'Only 20 validation quarters support selection among 22 approaches. Monthly target windows overlap and industries share shocks. Models remain fixed across 11 years. The 2015–2025 period has been inspected previously and is historical evaluation, not an untouched holdout. French research portfolios are revised and historical publication-time availability is unverified. Exponentiation and MAE selection do not target conditional mean variance or stress-tail accuracy. No forecast interval, significance, causal or live investment-performance claim is made. No additional predictors, macro variables, GARCH, covariance, optimization or portfolio backtest is added. Frozen opportunity models remain unchanged.']
    (OUT/'risk_summary.md').write_text('\n\n'.join(lines)+'\n')
    cells=[]
    def md(s): cells.append(nbf.v4.new_markdown_cell(s))
    def code(s): cells.append(nbf.v4.new_code_cell(s))
    md('# Task 5 — Industry volatility forecasting\n\nThe target is the sample standard deviation of next-three-calendar-month daily returns, annualized by √252. Volatility clustering and persistent industry differences motivate historical-risk forecasts. This executed notebook explains the predeclared experiment; it does not tune on historical evaluation.')
    code("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\nROOT = Path.cwd() if (Path.cwd()/'src').exists() else Path.cwd().parent\nOUT = ROOT/'results/risk'\ndef show(name):\n    display(pd.read_csv(OUT/(name+'.csv')))\ndef chart(name):\n    display(Image(filename=str(OUT/'charts'/name),width=1000))")
    sections=[
      ('Historical volatility persistence','The recent baseline forecasts volatility_63d; the long-term baseline uses volatility_252d. Neither is fitted. Both use original annualized decimal units.','validation_experiments','01_validation_errors.png'),
      ('HAR-style regression and log volatility','The adaptation combines log 21/63/252-day volatility in a linear forecast of log future volatility. OLS and Ridge alpha 0.1/1/10 are compared. Ridge scaling fits development rows only. Invalid or nonpositive values raise errors. Exponentiation ensures positive forecasts but does not necessarily estimate the conditional arithmetic mean.','feature_importance','08_feature_importance.png'),
      ('XGBoost regression and temporal selection','XGBoost predicts log future volatility from either three volatility inputs or the full eight-feature risk manifest. Numerical predictors retain their existing scales; industry is one-hot encoded only in configuration B. Depth 2/3, trees 100/200 and rates .03/.05 form the fixed grid. Fit training monthly outcomes through 2009, select quarterly outcomes 2010–2014, refit monthly development through 2014, then freeze. No 2026 outcomes or random split.','regression_metrics','02_evaluation_errors.png'),
      ('Out-of-sample forecast errors','Report MAE and RMSE in decimals and percentage points, R², signed bias, median absolute error, Pearson, quarterly Spearman and variance QLIKE. Negative error means underestimated risk. Outcomes are attached after forecasts.','regression_metrics','03_forecasts_scatter.png'),
      ('Forecast evolution and residuals','Banks, Oil and Softw were chosen before fitting. Annualized volatility percentages are plotted at the outcome quarter end. Level forecasts can lag sudden shocks even while cross-industry ranks remain informative.','realized_quantile_metrics','04_volatility_timeseries.png'),
      ('Cross-sectional risk rankings','Each approach produces exactly 49 forecasts per quarter. Rank 1 is lowest risk; industry breaks ties deterministically. Compare actual risk of predicted bottom/top five and their overlap with actual extremes. These are forecasting diagnostics only.','ranking_summary','06_ranking_correlations.png'),
      ('Market stress','The predefined COVID window is 2020 Q1, the 2022 window contains four quarters, and remaining has 39 quarters. Bias and underprediction fraction measure stress underestimation. Actual-risk quintiles are descriptive only.','stress_period_metrics','07_stress_bias.png')]
    for title,body,csv,png in sections:
        md('## '+title+'\n\n'+body); code(f"show('{csv}')\nchart('{png}')")
    code("chart('05_residuals.png')")
    md('## Three worked historical examples\n\nAll inputs are observed by the decision date. Tables show each approach’s forecast, actual next-quarter annualized volatility and signed error. Examples were predeclared, not picked for successful predictions.')
    for date,industry in config['examples']:
        code(f"examples = pd.read_csv(OUT/'worked_examples.csv')\ndisplay(examples[(examples.decision_date=='{date}') & (examples.industry=='{industry}')])")
    md('## Research conclusions and implications\n\nThe report below answers the research questions using the recorded results. The validation-selected approach supplies forecasts for a future merge with frozen LR opportunities; no risk-aware strategy is built. Dependence, overlapping labels, the previously inspected historical period, log retransformation and stress underprediction limit interpretation. Regression and classification metrics are not directly comparable.')
    code("display(Markdown((OUT/'risk_summary.md').read_text()))")
    md('## Integrity checks\n\nComplete universes, positive forecasts, target cutoff, model-selection chronology and prior-artifact preservation are verified separately from forecast quality.')
    code("pred = pd.read_csv(OUT/'evaluation_predictions.csv')\nassert len(pred)==4*2156\nassert pred.groupby(['model','decision_date']).size().eq(49).all()\nassert pred.predicted_volatility.gt(0).all()\nassert pred.target_end_date.max()=='2025-12-31'\nassert not pred.duplicated(['model','decision_date','industry']).any()\nselection=json.loads((OUT/'selected_model_configs.json').read_text())\nprovenance=json.loads((OUT/'model_provenance.json').read_text())\naudit=json.loads((OUT/'evaluation_audit.json').read_text())\nassert selection['selected_before_evaluation_utc'] < provenance['frozen_utc'] < audit['evaluated_utc']\nprint('Verified 8,624 forecasts, four complete 44-quarter universes, positive predictions and chronology.')")
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'sector-rotation','display_name':'Python (sector-rotation)','language':'python'}})
    nbf.write(nb,ROOT/'notebooks/05_volatility_forecasting.ipynb')


if __name__=='__main__': main()
