from pathlib import Path
p=Path('src/build_final_presentation.py');s=p.read_text();start=s.index('    for name,original in');end=s.index("    pd.DataFrame(manifest)",start)
s=s[:start]+'''    from sklearn.metrics import roc_curve
    predictions=read('results/opportunity/evaluation_predictions.csv')
    fig,ax=plt.subplots(figsize=(8,6))
    for name,g in predictions.groupby('model_id'):
        fpr,tpr,_=roc_curve(g.target_outperformance,g.predicted_probability)
        ax.plot(fpr,tpr,label='LR' if name=='logistic_regression' else 'XGBoost')
    ax.plot([0,1],[0,1],ls='--',color='gray');ax.set(xlabel='False-positive rate',ylabel='True-positive rate');ax.legend(fontsize=16)
    save('16_roc','results/opportunity/evaluation_predictions.csv; historical evaluation only')
    bins=read('results/opportunity/calibration_bins.csv').query("partition=='historical_evaluation'")
    fig,ax=plt.subplots(figsize=(8,6))
    for name,g in bins.groupby('model_id'):ax.plot(g.mean_probability,g.actual_fraction_positive,marker='o',label='LR' if name=='logistic_regression' else 'XGBoost')
    ax.plot([0,1],[0,1],ls='--',color='gray');ax.set(xlabel='Mean predicted probability',ylabel='Observed positive fraction',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=16)
    save('17_calibration','results/opportunity/calibration_bins.csv; historical evaluation only')
''' +s[end:]
s=s.replace("'Available: LR 13 raw features; risk 8. Final selected: LR 8, risk 3. Full source/membership details in CSV.'","''")
needle="    slide('Appendix D · Targets"
idx=s.index(needle)
s=s[:idx]+'''    for start in [0,8]:
        g=features.iloc[start:start+8]
        rows=[[r.feature,('O ' if r.available_opportunity else '')+('R' if r.available_risk else ''),('O ' if r.selected_opportunity else '')+('R' if r.selected_risk else '')] for r in g.itertuples()]
        slide('Appendix C · Available versus selected inputs','O = opportunity; R = risk. Available: 13 / 8. Selected: 8 / 3. Industry is categorical.','feature_dictionary.csv',columns=['Raw feature','Available','Selected'],rows=rows)
''' +s[idx:]
idx=s.index("    ex=final('worked_shortlist_comparison')\n    for date")
s=s[:idx]+'''    terms=read('results/robustness/logistic_cutoff_contributions.csv').query("decision_date=='2014-12-31'")
    terms['term']=terms.feature.map(lambda f:'Industry category' if f.startswith('industry__') else f.replace('numeric__',''))
    pivot=terms.pivot_table(index='term',columns='industry',values='contribution',aggfunc='sum').fillna(0)
    names=['Hlth','LabEq','Boxes','Chips']
    rows=[[f,*[f'{pivot.loc[f,n]:+.4f}' for n in names]] for f in pivot.index]
    slide('Appendix Q · Cutoff logit decomposition','Intercept + standardized numeric terms + active industry category = logit. Sigmoid(logit) = probability.','results/robustness/logistic_cutoff_contributions.csv',columns=['Actual fitted term',*names],rows=rows)
''' +s[idx:]
s=s.replace("'Information processing: analyze complex unstructured evidence", "'Opportunity prediction: uncertain rankings in this study\\nInformation processing: analyze complex unstructured evidence")
p.write_text(s)
