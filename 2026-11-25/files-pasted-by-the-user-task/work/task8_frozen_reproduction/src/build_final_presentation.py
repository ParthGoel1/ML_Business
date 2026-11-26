"""Build editable academic slides, actual speaker notes, PDF and source-linked assets."""
from pathlib import Path
import json,shutil,subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from consolidate_project import ROOT,OUT,TITLE,LIMITS,REFS,LABELS

NAVY='15304B'; BLUE='2979B8';TEAL='14877E';GRAY='526375'

def read(path):return pd.read_csv(ROOT/path)
def final(name):return pd.read_csv(OUT/f'{name}.csv')


def assets():
    folder=OUT/'presentation_assets';folder.mkdir(exist_ok=True);manifest=[]
    plt.rcParams.update({'font.size':16,'axes.titlesize':19,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.prop_cycle':plt.cycler(color=['#2979B8','#14877E','#8594A5','#C88B40','#754C99','#B76565'])})
    def save(name,source):
        plt.tight_layout();plt.savefig(folder/f'{name}.png',dpi=220,bbox_inches='tight');plt.savefig(folder/f'{name}.svg',bbox_inches='tight');plt.close();manifest.append({'asset':name,'source':source,'units':'See labelled axes; percent values explicitly scaled from decimals'})
    fig,ax=plt.subplots(figsize=(12,4));ax.axis('off')
    for x,text in [(0.15,'49 industries'),(.5,'Historical signals\nand ML rankings'),(.85,'5 allocations\n20% each')]:ax.text(x,.55,text,ha='center',va='center',fontsize=24,bbox={'facecolor':'#EEF5F8','edgecolor':'#2979B8','pad':15})
    ax.annotate('',(.37,.55),(.25,.55),arrowprops={'arrowstyle':'->','color':'#15304B'});ax.annotate('',(.74,.55),(.63,.55),arrowprops={'arrowstyle':'->','color':'#15304B'})
    save('01_selection_problem','Task 8 assumed business mandate; no synthetic financial data')
    fig,ax=plt.subplots(figsize=(12,3));ax.barh([0],[20],left=1990,color='#2979B8');ax.barh([0],[5],left=2010,color='#14877E');ax.barh([0],[11],left=2015,color='#8594A5');ax.set(yticks=[],xticks=[1990,2010,2015,2026],xlabel='Outcome years')
    for x,t in [(2000,'Train\n11,613 monthly'),(2012.5,'Validate\n20 quarters'),(2020.5,'Evaluate\n44 quarters')]:ax.text(x,0,t,ha='center',va='center',color='white',fontsize=16)
    save('02_temporal_timeline','results/features/split_summary.csv')
    ab=read('results/opportunity/ablation_best_candidates.csv');fig,ax=plt.subplots(figsize=(10,5));ab.pivot(index='feature_group',columns='model_family',values='mean_quarterly_precision_at_5').mul(100).plot.bar(ax=ax,rot=0,color=['#2979B8','#14877E']);ax.set(ylabel='Validation Precision@5 (%)',xlabel='Feature group',ylim=(0,75));ax.legend(['Logistic Regression','XGBoost']);save('03_opportunity_ablation','results/opportunity/ablation_best_candidates.csv')
    cl=read('results/opportunity/classification_metrics.csv').query("partition=='historical_evaluation'");fig,ax=plt.subplots(figsize=(10,4));ax.bar(['Momentum','Logistic Regression','XGBoost'],[45.9090909,*list(cl.mean_quarterly_precision_at_5*100)]);ax.set(ylabel='Historical Precision@5 (%)',ylim=(0,60));save('04_classification','results/opportunity/classification_metrics.csv; results/risk_aware/portfolio_performance.csv')
    risk=read('results/risk/regression_metrics.csv').query("partition=='historical_evaluation'");fig,ax=plt.subplots(figsize=(11,4));ax.bar(['Recent\npersistence','Long-term\npersistence','HAR Ridge','XGBoost'],risk.mae_percentage_points);ax.set(ylabel='Volatility MAE (percentage points)',ylim=(0,8));save('05_risk_error','results/risk/regression_metrics.csv')
    rp=read('results/risk/evaluation_predictions.csv').query("model=='xgb_A_d2_n100_lr0.03'");fig,ax=plt.subplots(figsize=(7,5));ax.scatter(rp.actual_volatility*100,rp.predicted_volatility*100,s=10,alpha=.3);ax.plot([0,100],[0,100],ls='--',color='gray');ax.set(xlabel='Actual annualized volatility (%)',ylabel='Forecast (%)');save('06_risk_scatter','results/risk/evaluation_predictions.csv')
    lam=read('results/risk_aware/validation_risk_weight_results.csv').query("strategy in ['C','D','E','F']").groupby('risk_weight').sharpe_ratio.mean();fig,ax=plt.subplots(figsize=(9,4));ax.plot(lam.index,lam.values,marker='o');ax.set(xlabel='Risk weight λ (0 is reference)',ylabel='Mean net monthly Sharpe');save('07_validation_weight','results/risk_aware/validation_risk_weight_results.csv')
    monthly=read('results/risk_aware/monthly_portfolio_returns.csv');monthly.date=pd.to_datetime(monthly.date)
    for dd,name in [(False,'08_wealth'),(True,'09_drawdowns')]:
        fig,ax=plt.subplots(figsize=(12,5))
        for s in ['A','B','D','F','market']:
            r=monthly[monthly.strategy==s].set_index('date').gross_return;w=(1+r).cumprod();v=(w/np.maximum.accumulate(np.r_[1,w])[1:]-1)*100 if dd else 100*w
            ax.plot(v,label=LABELS[s])
        ax.set(ylabel='Drawdown (%)' if dd else 'Wealth from $100',xlabel='Year');ax.legend(fontsize=12,ncol=2);save(name,'results/risk_aware/monthly_portfolio_returns.csv')
    perf=final('final_strategy_performance').query('cost_bps==0').set_index('strategy');fig,ax=plt.subplots(figsize=(10,5))
    for s in ['A','B','xgboost','D','F','market']:
        r=perf.loc[s];ax.scatter(r.annualized_volatility*100,r.cagr*100,s=80);ax.annotate(s,(r.annualized_volatility*100,r.cagr*100),xytext=(6,5),textcoords='offset points')
    ax.set(xlabel='Portfolio volatility (%)',ylabel='Gross CAGR (%)');save('10_risk_return','results/final/final_strategy_performance.csv')
    cost=read('results/robustness/transaction_cost_sensitivity.csv');fig,ax=plt.subplots(figsize=(10,5))
    for s in ['A','B','D','F','market']:
        g=cost[cost.strategy==s];ax.plot(g.cost_bps,g.cagr*100,label=LABELS[s])
    ax.set(xlabel='Cost per one-way turnover (bps)',ylabel='Net CAGR (%)');ax.legend(fontsize=12);save('11_costs','results/robustness/transaction_cost_sensitivity.csv')
    ex=final('worked_shortlist_comparison').query("decision_date=='2014-12-31' and selected");fig,ax=plt.subplots(figsize=(12,5));ax.axis('off')
    for i,s in enumerate(['A','B','F']):
        names=ex[ex.strategy==s].sort_values('rank').industry.tolist();ax.text(.04+i*.33,.95,s+' '+LABELS[s]+'\n\n'+'\n'.join(names),va='top',fontsize=22)
    save('12_shortlists','results/final/worked_shortlist_comparison.csv')
    ci=read('results/robustness/bootstrap_confidence_intervals.csv').query("comparison=='B-A' and cost_bps==0 and metric=='cagr'");fig,ax=plt.subplots(figsize=(10,4))
    for i,r in enumerate(ci.itertuples()):ax.plot([100*r.lower_95,100*r.upper_95],[i,i],lw=4);ax.scatter(100*r.estimate,i,color='#15304B',zorder=3)
    ax.set(yticks=range(3),yticklabels=[f'{x} quarters' for x in ci.block_quarters],xlabel='LR minus momentum CAGR (pp)');ax.axvline(0,ls='--',color='gray');save('13_bootstrap','results/robustness/bootstrap_confidence_intervals.csv')
    sub=read('results/robustness/subperiod_performance.csv').query("cost_bps==0 and strategy in ['A','B']");fig,ax=plt.subplots(figsize=(10,5));sub.pivot(index='period',columns='strategy',values='cagr').mul(100).plot.bar(ax=ax,rot=0);ax.set(ylabel='Gross CAGR (%)',xlabel='');ax.legend(['Momentum','LR']);save('14_subperiods','results/robustness/subperiod_performance.csv')
    terms=read('results/robustness/logistic_feature_contributions.csv').query("decision_date=='2014-12-31' and industry in ['Ships','Rtail']");terms=terms[terms.feature.str.startswith('numeric__')];fig,ax=plt.subplots(figsize=(11,5));terms.pivot(index='feature',columns='industry',values='contribution').rename(index=lambda x:x.replace('numeric__','')).plot.barh(ax=ax);ax.set(xlabel='Contribution to logit (excluding intercept and category)');save('15_lr_contribution','results/robustness/logistic_feature_contributions.csv')
    from sklearn.metrics import roc_curve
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
    pd.DataFrame(manifest).to_csv(folder/'asset_manifest.csv',index=False)


def build():
    assets();dest=OUT/'presentation';dest.mkdir(exist_ok=True)
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    deck=[];notes=[]
    def textbox(slide,text,x,y,w,h,size=28,bold=False,color=NAVY):
        box=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=box.text_frame;tf.word_wrap=True
        for i,line in enumerate(str(text).split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Arial';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color);p.space_after=Pt(8)
        return box
    def slide(title,body='',source='',time=0,script='',image=None,rows=None,columns=None):
        s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor(255,255,255)
        textbox(s,title,.5,.3,12.25,.9,31,True)
        if image:
            from PIL import Image
            p=OUT/'presentation_assets'/f'{image}.png';im=Image.open(p);w=7.1;h=w*im.height/im.width
            if h>4.9:h=4.9;w=h*im.width/im.height
            s.shapes.add_picture(str(p),Inches(.55),Inches(1.5),width=Inches(w),height=Inches(h))
            if body:textbox(s,body,8,1.5,4.8,4.9,25)
        elif rows is not None:
            table=s.shapes.add_table(len(rows)+1,len(columns),Inches(.55),Inches(1.45),Inches(12.2),Inches(min(4.9,.45*(len(rows)+1)))).table
            for j,col in enumerate(columns):table.cell(0,j).text=str(col)
            for i,row in enumerate(rows,1):
                for j,value in enumerate(row):table.cell(i,j).text=str(value)
            font=18 if title.startswith('Appendix C') else 22 if len(rows)<8 and len(columns)<5 else 16 if len(rows)>12 else 18
            for i in range(len(rows)+1):
                for j in range(len(columns)):
                    cell=table.cell(i,j);cell.fill.solid();cell.fill.fore_color.rgb=RGBColor.from_string(NAVY if i==0 else ('EDF4F8' if i%2 else 'FFFFFF'))
                    for p in cell.text_frame.paragraphs:p.font.name='Arial';p.font.size=Pt(font);p.font.color.rgb=RGBColor.from_string('FFFFFF' if i==0 else NAVY)
            if body:textbox(s,body,.65,6.05,12,0.75,19)
        else:textbox(s,body,.65,1.5,12,4.95,28 if len(body)<420 else 24)
        textbox(s,f'{len(prs.slides):02d}   '+source,.55,7.02,12.2,.3,10,color=GRAY)
        note=f'Suggested time: {time} seconds.\n\n{script or body}\n\nSource: {source}'
        s.notes_slide.notes_text_frame.text=note
        deck.append({'slide':len(prs.slides),'title':title,'main':len(prs.slides)<=11,'seconds':time,'source':source,'notes':note});notes.append(note)
        return s
    times=[45,60,60,75,60,75,60,75,90,90,30]
    scripts=[
    'Imagine a concentrated US equity fund with more opportunities than it can pursue. It can allocate to only five of 49 industries. That five-slot limit is our assumed business mandate, not a rule at a named firm. Every quarter the fund ranks prospects and initially invests twenty percent in each selected industry. Our question is whether machine learning improves that selection over traditional momentum, and whether forecasts of risk improve the decisions. This is a historical simulation, not live investment advice. We begin with the data behind those decisions.',
    'We use four public Kenneth French datasets: daily and monthly industry returns and daily and monthly market factors. Companies are value weighted within each research industry portfolio. Our five industry allocations are equal weighted at formation, which is a different weighting level. The research period is 1990 through 2025. One supervised row represents one industry at one decision date. We have 21,168 monthly rows and 7,056 quarterly rows, including excluded rows retained for audit. These are research portfolios, not directly tradable ETFs, and the preserved data are a revised September 2026 vintage. Next, what can a simple financial rule achieve?',
    'Momentum means recent winners may continue doing well. At each quarter end we compound each industry’s six monthly returns, rank all 49 and select five. We initially allocate twenty percent to each, then let their weights drift as prices change over the next three months. Momentum achieved 13.62 percent annual compound growth, versus 13.32 for the market. But annualized portfolio volatility was 21.22 percent versus 15.54, and its hit rate was 45.91 percent. That hit rate is the fraction of selected industries that beat the market. This gives us a meaningful, imperfect benchmark rather than an artificially weak comparison. We now build historical inputs for machine learning.',
    'Our fifteen raw features describe momentum, historical industry risk, market conditions and industry identity. The opportunity target is a binary label: did the industry’s compounded next-quarter return exceed the market? The classifier directly predicts that probability. We do not separately forecast future market returns, and future returns never enter the decision inputs. The risk target is annualized daily volatility over the next three calendar months. Volatility measures the size of fluctuations, not the direction of returns. For example, our December 2019 Oil risk forecast was 18.48 percent, while later volatility was 82.24 percent. The historical inputs and subsequent outcome are deliberately separated. The next issue is how we avoid looking into the future.',
    'Candidate models fit monthly training observations with outcomes through 2009. We select configurations on twenty quarterly validation decisions from 2010 through 2014. Selected models are then refitted on combined development data and frozen for forty-four historical evaluation quarters. Target windows that cross a boundary are purged. Scalers and encoders fit only permitted development rows. Random splitting would mix overlapping outcomes and shared industry shocks across partitions. The evaluation period had already been inspected for baselines, so we call it historical evaluation rather than a pristine holdout. We use the same chronology for both modeling problems. Let us look at opportunity prediction first.',
    'Logistic Regression adds weighted historical inputs and converts the total into an outperformance probability. XGBoost combines shallow decision trees and can model nonlinear interactions. We tested thirty-six prescribed candidates. Adding historical risk improved best validation Precision at five, but adding market context did not. Validation selected strongly regularized Logistic Regression with eight raw inputs and C equal to 0.01. Historically its hit rate was 48.18 percent against momentum’s 45.91 percent, only five additional hits across 220 selections. Its pooled AUC was 0.4983, approximately chance. Within-quarter ranking was modestly better. These results are encouraging for the shortlist but do not establish reliable return prediction. Risk forecasting offers a different test.',
    'Volatility often clusters: a turbulent month is commonly followed by another turbulent month, even when return direction remains unpredictable. Recent historical volatility is therefore a strong baseline. The preferred XGBoost risk model uses only three historical volatility horizons. It reduced historical absolute forecast error from 6.788 to 5.862 percentage points, about 13.6 percent. HAR Ridge was slightly better historically, but XGBoost stays preferred because it won validation. The quarterly risk-ranking correlation was 0.8244, with persistence already close. All approaches severely underestimated the COVID shock. Useful relative-risk information is not the same as reliable crash prediction. We next connect these forecasts to decisions.',
    'We turn opportunity into a cross-industry percentile and reverse the volatility rank so lower risk is more attractive. The combined score is a weighted average of those two percentiles. Validation selected lambda equal to 0.75, the upper end of our tested grid. Risk therefore receives seventy-five percent of the ranking weight. The selection criterion was mean net monthly Sharpe across the four risk-aware strategies, using twenty validation quarters. The two-by-three design compares momentum or LR with no risk adjustment, historical risk or forecast risk. It isolates the incremental role of each component. This score is a ranking heuristic, not expected return, a Sharpe forecast or covariance optimization. A real shortlist makes the change more concrete.',
    'For the December 2014 decision, momentum selected Transportation, Retail, Apparel, Defense and Healthcare. LR retained Transportation, Defense and Healthcare, but replaced Retail and Apparel with Shipbuilding and Railroad Equipment and Measuring and Control Equipment. We computed the actual transformed-feature contributions and intercept; they sum to the model logit. Ships and LabEq entered because their total fitted scores exceeded the cutoff, not because later returns were known. The appendix shows the numerical and categorical terms. With forecast risk, Retail returns alongside Food, Beer, Consumer Goods and Restaurants, Hotels and Motels. Retail’s opportunity percentile was 0.4375 and risk attractiveness 0.9583, yielding a score of 0.8281. Subsequent returns are separate evidence: momentum earned 4.09 percent, LR 6.08 percent and the market 1.70 percent. We now ask whether these decisions helped over the full period.',
    'LR produced the highest core historical growth, 16.35 percent, with 18.84 percent portfolio volatility and a Sharpe of 0.799. Sharpe measures average return above cash relative to fluctuations in that excess return. XGBoost opportunity was weaker. Adding forecast risk to LR reduced volatility to 12.86 percent and turnover to 47.44 percent, but CAGR fell to 10.20 percent and Sharpe to 0.671. Historical risk gave similar trade-offs. Costs reduce all active results and the market benchmark is uncharged. More importantly, the LR-minus-momentum CAGR advantage of 2.73 percentage points has a paired block-bootstrap interval from minus 7.67 to plus 11.12. It spans zero, and the advantage changes across subperiods. These are conditional historical findings, not statistically established superiority. Our conclusion follows from that distinction.',
    'Machine learning supplies information, but the decision rule and business objective determine its value. Return discrimination was weak; risk forecasts were useful but missed shocks. Simpler models were competitive. Revised data, limited dependent decisions, repeated validation selection and illustrative costs limit what we can claim. This project does not establish a reliable market-beating strategy. Thank you; the appendix supports questions about methodology, actual decisions and reproducibility.'
    ]
    slide('Choosing 5 Investment Opportunities from 49 Industries',TITLE+'\n\nAssumed concentrated fund mandate\nQuarterly decisions, long-only holdings\nHistorical simulation', 'Task 8 business mandate; project_one_pager.md',times[0],scripts[0],image='01_selection_problem')
    slide('36 Years of Historical Financial Evidence','21,168 monthly panel rows\n7,056 quarterly panel rows\n15 raw features\n\nOne row = industry × decision date\nResearch portfolios, not ETFs','dataset_summary.csv; Kenneth French Data Library',times[1],scripts[1],image='02_temporal_timeline')
    slide('What Can We Achieve Without Machine Learning?','Six-month compounded history → quarter-end ranking → three-month holding\n\nSelect five; allocate 20% each; allow monthly weight drift\n\nMomentum: CAGR 13.62%, volatility 21.22%, Precision@5 45.91%\nMarket: CAGR 13.32%, volatility 15.54%','results/baseline; results/risk_aware/portfolio_performance.csv',times[2],scripts[2])
    slide('Transforming Financial History into ML Inputs','Momentum: 1, 6 and 12–1 months\nRisk: volatility, beta and drawdown\nContext: market, breadth, SMB and HML\nIdentity: unordered industry category\n\nTargets: next-quarter outperformance probability and volatility\nFuture market returns create labels; they are never predictors.','feature_dictionary.csv; target_definitions.md; Oil example in results/risk/worked_examples.csv',times[3],scripts[3])
    slide('Learning from the Past Without Looking into the Future','Purge boundary-crossing targets\nFit preprocessing on training only\nSelect on validation, then refit\nFreeze before historical evaluation\n\nOverlapping labels; previously inspected evaluation period','results/features/split_summary.csv; model provenance records',times[4],scripts[4],image='02_temporal_timeline')
    slide('Predicting Market Outperformance Is Difficult','Selected: LR, group B, C=0.01\n\nHistorical Precision@5\nMomentum 45.91%\nLR 48.18% | XGB 47.73%\n\nLR pooled AUC 0.4983\nOnly five additional hits','results/opportunity/ablation_best_candidates.csv; classification_metrics.csv',times[5],scripts[5],image='03_opportunity_ablation')
    slide('Investment Risk Is More Predictably Structured','Selected on validation: XGBoost\nThree volatility horizons\n\n13.6% lower historical MAE versus recent persistence\nRisk-ranking correlation 0.8244\n\nSevere COVID underprediction','results/risk/regression_metrics.csv; worked_examples.csv',times[6],scripts[6],image='05_risk_error')
    slide('From ML Predictions to Investment Selection','S = 0.25 × opportunity percentile + 0.75 × risk attractiveness\nRisk gets 75% weight; this discards magnitudes and ignores covariance.','results/risk_aware/selected_risk_weight.json',times[7],scripts[7],columns=['Opportunity','No risk','Historical risk','Forecast risk'],rows=[['Momentum','A','C','E'],['Logistic Regression','B','D','F']])
    rows=[['Momentum','LR opportunity','LR + forecast risk'],['Transportation','Shipbuilding / rail equipment','Retail'],['Retail','Transportation','Food Products'],['Apparel','Defense','Beer & Liquor'],['Defense','Healthcare','Consumer Goods'],['Healthcare','Measuring / control equipment','Restaurants, Hotels, Motels']]
    slide('How Does ML Change an Actual Investment Decision?','Decision: 31 Dec 2014. Retail score 0.8281. Subsequent Q1 returns: A 4.09%, B 6.08%, market 1.70%.','worked_shortlist_comparison.csv; logistic_feature_contributions.csv',times[8],scripts[8],columns=rows[0],rows=rows[1:])
    slide('Better Predictions Do Not Guarantee Better Investments','B: CAGR 16.35%, Sharpe 0.799\nF: CAGR 10.20%, Sharpe 0.671\n\nF lowers risk and turnover, sacrificing return\n\nB−A CAGR: +2.73 pp\n95% CI: −7.67 to +11.12 pp','final_strategy_performance.csv; robustness_summary.csv (4-quarter blocks)',times[9],scripts[9],image='10_risk_return')
    slide('Machine Learning Is Decision Support, Not a Crystal Ball','Outperformance prediction remains difficult.\nHistorical volatility provides useful risk information.\nBetter predictions do not guarantee better investment outcomes.\nSimpler models can be competitive.\n\nLimited dependent decisions, revised data, shock risk and illustrative costs prevent a reliable market-beating claim.','research_findings.md; limitations.md',times[10],scripts[10])
    # Technical appendix, paginated for readability.
    industries=final('industry_dictionary')
    for start in range(0,49,13):
        g=industries.iloc[start:start+13];slide(f'Appendix A · Investment universe {start+1}–{start+len(g)}',source='Official Siccodes49.txt; industry_dictionary.csv',columns=['ID','Official industry description'],rows=g[['industry','official_description']].values.tolist())
    slide('Appendix B · Data methodology','September 2026 CRSP vintage, downloaded 25 Nov 2026\nFour public sources: daily/monthly industry returns and factors\nSource percentages → decimals; sentinels → missing\nNo imputation or clipping; extremes retained and flagged\nValue-weighted firms, equal-weighted industry allocations\nChecksums preserve source bytes; publication timing unverified','data_sources.md; raw/download_manifest.json')
    ds=final('dataset_summary');slide('Appendix B · Verified dataset dimensions',source='dataset_summary.csv',columns=['Dataset','Rows','CSV columns'],rows=ds[['dataset','rows','csv_columns']].values.tolist())
    features=final('feature_dictionary')
    for start in range(0,15,5):
        g=features.iloc[start:start+5];rows=[]
        for r in g.itertuples():rows.append([r.feature,r.formula,str(r.historical_lookback),('LR ' if r.selected_opportunity else '')+('Risk' if r.selected_risk else '')])
        slide(f'Appendix C · Feature dictionary {start+1}–{start+len(g)}','','feature_dictionary.csv',columns=['Feature','Formula','Window','Selected'],rows=rows)
    for start in [0,8]:
        g=features.iloc[start:start+8]
        rows=[[r.feature,('O ' if r.available_opportunity else '')+('R' if r.available_risk else ''),('O ' if r.selected_opportunity else '')+('R' if r.selected_risk else '')] for r in g.itertuples()]
        slide('Appendix C · Available versus selected inputs','O = opportunity; R = risk. Available: 13 / 8. Selected: 8 / 3. Industry is categorical.','feature_dictionary.csv',columns=['Raw feature','Available','Selected'],rows=rows)
    slide('Appendix D · Targets and boundary purging','Outperformance: next three calendar-month industry return > market return\nRisk: future daily sample SD × √252 over the same months\nHAR/XGB predict log risk, then exponentiate without bias correction\nPurge windows crossing 2009/2010 or 2014/2015; exclude 2026 outcomes\nNo random split; monthly outcomes overlap','target_definitions.md')
    slide('Appendix E · Logistic Regression','Logit = intercept + Σ transformed input × coefficient\nProbability = 1 / (1 + exp(−logit))\nNumerical StandardScaler; industry OneHotEncoder\nL2 regularization, C=0.01, lbfgs, max_iter=5000\nC grid: .01, .1, 1, 10 for each of three feature groups\nShared context shifts fixed additive logits equally within a date','results/opportunity/experiment_config.json; selected_model_configs.json')
    slide('Appendix F · XGBoost methodology','Shallow boosted trees capture nonlinear relationships\nGrid: depth 2/3, trees 100/200, rate .03/.05\nFixed: min_child_weight 10, subsample .8, colsample .8, λ 5\nOpportunity winner: B, depth 3, 200 trees, .03\nRisk winner: volatility-only, depth 2, 100 trees, .03\nSeed 42; no evaluation-driven tuning','Task 4/5 experiment_config.json; Chen & Guestrin 2016')
    slide('Appendix G · HAR-style risk forecasting','Log future volatility from log historical 21/63/252-day volatility\nOLS versus Ridge alpha .1 / 1 / 10; selected Ridge alpha 10\nRidge standardizes log predictors inside development fitting\nBaselines: recent 63-day and long-term 252-day persistence\nAdaptation of HAR-RV, not an exact replication\nExponentiation need not estimate conditional arithmetic mean','results/risk; Corsi 2009')
    ab=read('results/opportunity/ablation_best_candidates.csv').sort_values(['model_family','feature_group']);slide('Appendix H · Validation ablation winners',source='results/opportunity/ablation_best_candidates.csv',columns=['Model','Group','Precision@5','Log loss'],rows=[[r.model_family,r.feature_group,f'{100*r.mean_quarterly_precision_at_5:.0f}%',f'{r.log_loss:.4f}'] for r in ab.itertuples()])
    cl=read('results/opportunity/classification_metrics.csv').query("partition=='historical_evaluation'");slide('Appendix I · Historical classification metrics','Probabilities are imperfectly calibrated; no calibration or threshold tuning. Stronger realized wealth does not prove reliable discrimination.','results/opportunity/classification_metrics.csv; calibration_summary.csv',columns=['Metric','LR','XGBoost'],rows=[[m,*[f'{v:.4f}' for v in cl[m]]] for m in ['roc_auc','mean_quarterly_roc_auc','balanced_accuracy','precision','recall','f1','log_loss','brier_score']])
    slide('Appendix I · Hit rates and calibration','LR confidence exceeds accuracy by 3.31 pp\nXGB by 3.74 pp\n\nMean probabilities 0.5055 / 0.5084\nActual positive fraction 0.4634\n\nBinary labels ignore payoff magnitudes','classification_metrics.csv; calibration_summary.csv',image='04_classification')
    slide('Appendix I · ROC curves','Pooled AUC is near chance.\n\nWithin-quarter ranking and pooled discrimination answer different questions.','results/opportunity/evaluation_predictions.csv',image='16_roc')
    slide('Appendix I · Probability reliability','Probabilities are uncalibrated.\n\nNo recalibration was selected after observing evaluation results.','results/opportunity/calibration_bins.csv',image='17_calibration')
    risk=read('results/risk/regression_metrics.csv').query("partition=='historical_evaluation'");slide('Appendix J · Risk forecast metrics','Volatility errors in percentage points. Persistence already ranks risk strongly.','results/risk/regression_metrics.csv',columns=['Approach','MAE pp','RMSE pp','R²','Spearman','QLIKE'],rows=[[{'persistence_63d':'Recent','persistence_252d':'Long-term','har_ridge_10':'HAR Ridge','xgb_A_d2_n100_lr0.03':'XGBoost'}.get(r.model,r.model),*[f'{v:.3f}' for v in [r.mae_percentage_points,r.rmse_percentage_points,r.r_squared,r.mean_quarterly_spearman,r.qlike]]] for r in risk.itertuples()])
    slide('Appendix J · Forecasts miss common shocks','Oil, decision Dec 2019\nForecast: 18.48%\nRealized: 82.24%\n\nEvery approach underestimated every industry in COVID Q1\nRelative ranking is not crash protection','results/risk/evaluation_predictions.csv; worked_examples.csv',image='06_risk_scatter')
    perf=final('final_strategy_performance');gross=perf.query('cost_bps==0')
    for start in [0,6]:
        g=gross.iloc[start:start+6];rows=[]
        for r in g.itertuples():net=perf[(perf.strategy==r.strategy)&perf.cost_bps.eq(25)].iloc[0];rows.append([r.label,f'{r.cagr:.2%}',f'{net.cagr:.2%}',f'{r.annualized_volatility:.2%}',f'{r.sharpe_ratio:.3f}'])
        slide('Appendix K · Full strategy results','Common cash start; monthly-frequency risk metrics. Exploratory: 12–1 and risk-adjusted momentum.','final_strategy_performance.csv',columns=['Strategy','Gross CAGR','25-bps CAGR','Volatility','Sharpe'],rows=rows)
    slide('Appendix L · Portfolio accounting','Start quarter: five holdings at 20% each\nHold three months; weights drift with returns\nOne-way turnover = half absolute changes in risky + cash weights\nInitial cash-to-invested turnover = 1\nFirst-month net = (1 − cost × turnover)(1 + gross) − 1\nMarket benchmark uncharged; costs illustrative','src/backtest.py; baseline_summary.md')
    slide('Appendix M · Wealth','Gross wealth from $100\n\nB has greater realized wealth\nF trades return for lower volatility\n\nNo future-performance guarantee','results/risk_aware/monthly_portfolio_returns.csv',image='08_wealth')
    slide('Appendix M · Drawdowns','Drawdown measures loss from prior peak\nInitial wealth included\n\nMonthly observations can miss intramonth extremes','results/risk_aware/monthly_portfolio_returns.csv',image='09_drawdowns')
    slide('Appendix N · Cost sensitivity','Fixed rates: 0, 10, 25, 50, 100 bps\n\nAt 100 bps CAGR:\nA 10.57%\nB 13.68%\nF 8.12%\n\nNo retrospective strategy selection','results/robustness/transaction_cost_sensitivity.csv',image='11_costs')
    slide('Appendix O · Subperiods and stress','LR leads in 2015–2019 and 2022–2025\nMomentum leads in 2020–2021\n\nCOVID Q1: B −21.82%, F −17.87%\n2022: B +16.42%, F +3.27%\n\nDescriptive, unstable short windows','subperiod_performance.csv; risk_aware/stress_period_results.csv',image='14_subperiods')
    slide('Appendix P · Paired block bootstrap','10,000 replications; seed 42\nPrimary 4 quarters; sensitivity 2/8\nThree months stay inside each quarter\nSame blocks for strategies, RF and hit counts\n\nConditional intervals exclude much selection uncertainty','results/robustness/bootstrap_confidence_intervals.csv',image='13_bootstrap')
    slide('Appendix Q · Actual LR score contributions','Ships versus Retail, Dec 2014\n\nNumerical terms shown\nFull CSV includes intercept and industry terms\n\nAll sums reconcile to decision_function\nAssociations, not causes','results/robustness/logistic_feature_contributions.csv',image='15_lr_contribution')
    cutoff=read('results/robustness/logistic_cutoff_examples.csv').query("decision_date=='2014-12-31'").sort_values('rank')
    slide('Appendix Q · The actual selection cutoff','Rank 5 enters; rank 6 does not. The small probability gap is not evidence of a large expected-return difference.','results/robustness/logistic_cutoff_examples.csv',columns=['Industry','Rank','Probability','Logit'],rows=[[r.industry,r.rank,f'{r.predicted_probability:.5f}',f'{r.logit:.5f}'] for r in cutoff.itertuples()])
    terms=read('results/robustness/logistic_cutoff_contributions.csv').query("decision_date=='2014-12-31'")
    terms['term']=terms.feature.map(lambda f:'Industry category' if f.startswith('industry__') else f.replace('numeric__',''))
    pivot=terms.pivot_table(index='term',columns='industry',values='contribution',aggfunc='sum').fillna(0)
    names=['Hlth','LabEq','Boxes','Chips']
    rows=[[('Vol ratio 21/252' if f=='volatility_ratio_21_252' else f),*[f'{pivot.loc[f,n]:+.4f}' for n in names]] for f in pivot.index]
    slide('Appendix Q · Cutoff logit decomposition','Intercept + standardized numeric terms + active industry category = logit. Sigmoid(logit) = probability.','results/robustness/logistic_cutoff_contributions.csv',columns=['Actual fitted term',*names],rows=rows)
    ex=final('worked_shortlist_comparison')
    for date in ['2019-12-31','2021-12-31']:
        rows=[[s,', '.join(ex[(ex.decision_date==date)&ex.strategy.eq(s)&ex.selected].sort_values('rank').industry)] for s in ['A','B','F']]
        outcomes=read('results/risk_aware/quarterly_portfolio_returns.csv').query('decision_date==@date and strategy in ["A","B","F","market"]')
        outcome_text='Subsequent gross returns: '+', '.join(f'{r.strategy} {r.gross_return:.2%}' for r in outcomes.itertuples())+'.'
        slide('Appendix R · Decision '+date,outcome_text,'worked_shortlist_comparison.csv',columns=['Strategy','Five industries in ranking order'],rows=rows)
    slide('Appendix S · AI value in financial markets','Opportunity prediction: uncertain rankings in this study\nInformation processing: analyze complex unstructured evidence\nRisk forecasting: support monitoring and scenario assessment\nPortfolio construction: translate information into constraints\nExecution: automate trading processes\nMarket making and liquidity: estimation and monitoring\n\nEconomic usefulness need not require absolute return prediction.','IMF GFSR October 2024, Chapter 3; no proprietary profitability claim')
    slide('Appendix T · Limitations','Assumed mandate; research portfolios; revised data\nUnverified publication timing; overlapping/dependent observations\n20 validation and 44 evaluation quarters; repeated selection\nWeak classification; shock underprediction; fixed models\nRanks discard magnitudes; no covariance risk\nIllustrative costs; conditional bootstrap intervals','limitations.md')
    slide('Appendix T · Future research, not implemented','Expected-excess-return regression\nPoint-in-time fundamentals and macro interactions\nWalk-forward retraining\nCovariance-aware and cost-aware allocation\nTradable ETF implementation\n\nThese are proposed extensions, not completed experiments.','project_summary.md: future research')
    slide('Appendix U · Sources and reproducibility','Kenneth French Data Library and official industry definitions\nFama–French; Jegadeesh–Titman; Corsi; Chen–Guestrin; Künsch\nIMF October 2024 GFSR Chapter 3\n\npython reproduce_project.py --use-local-data --frozen-experiment --run-tests\nPreserved local vintage; isolated outputs; no overwrite by default','data_sources.md; verified_references.csv; README; SUBMISSION_CHECKLIST.md')
    prs.core_properties.title=TITLE;prs.core_properties.subject='Prospect Selection · ML for Business Analytics · MS in AI, Plaksha University'
    ppt=dest/'industry_rotation_presentation.pptx';prs.save(ppt)
    assert len(deck[:11])==11 and sum(d['seconds'] for d in deck[:11])==720
    (dest/'presentation_slide_outline.md').write_text('# Slide outline\n\n'+'\n'.join(f"{d['slide']}. {d['title']} ({'main' if d['main'] else 'appendix'})" for d in deck))
    (dest/'presentation_speaker_notes.md').write_text('# Speaker script\n\nMain duration: 720 seconds (12 minutes). Q&A: six minutes. Generic division: Speaker 1 slides 1–3; Speaker 2 slides 4–7; Speaker 3 slides 8–11. Adjust sections to actual team size so every member participates. No names assumed.\n\n'+'\n\n'.join(f"## Slide {d['slide']}: {d['title']}\n\n{d['notes']}\n\nIf time is low: state the slide’s central result and transition; leave technical details for the appendix." for d in deck[:11]))
    (dest/'slide_sources.md').write_text('# Slide sources\n\n'+'\n'.join(f"- Slide {d['slide']}: {d['source']}" for d in deck)+'\n\n'+'\n'.join(f'- [{n}]({u}): {why}' for n,u,why in REFS))
    (dest/'deck_manifest.json').write_text(json.dumps({'title':TITLE,'main_slides':11,'appendix_slides':len(deck)-11,'duration_seconds':720,'slides':deck},indent=2))
    converter=shutil.which('soffice')
    if converter:
        result=subprocess.run([converter,'--headless','--convert-to','pdf','--outdir',str(dest),str(ppt)],capture_output=True,text=True)
        (dest/'pdf_conversion.log').write_text(result.stdout+'\n'+result.stderr)
        if result.returncode or not ppt.with_suffix('.pdf').exists():raise RuntimeError('PDF conversion failed; see pdf_conversion.log')
    else:
        (dest/'PDF_EXPORT_REQUIRED.md').write_text('PDF export unavailable. Run: soffice --headless --convert-to pdf --outdir results/final/presentation results/final/presentation/industry_rotation_presentation.pptx\n')
    print('Created',len(deck),'slides:',11,'main and',len(deck)-11,'appendix')


if __name__=='__main__':build()
