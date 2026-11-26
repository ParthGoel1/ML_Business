from pathlib import Path
p=Path('src/build_final_presentation.py');s=p.read_text().replace("rows=[[f,*[f'{pivot.loc[f,n]:+.4f}'", "rows=[[('Vol ratio 21/252' if f=='volatility_ratio_21_252' else f),*[f'{pivot.loc[f,n]:+.4f}'").replace("'results/opportunity/charts/02_roc_curves.png',image='16_roc'","'results/opportunity/evaluation_predictions.csv',image='16_roc'").replace("'results/opportunity/charts/03_probability_calibration.png',image='17_calibration'","'results/opportunity/calibration_bins.csv',image='17_calibration'")
p.write_text(s)
