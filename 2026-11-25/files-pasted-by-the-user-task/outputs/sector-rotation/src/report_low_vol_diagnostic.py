"""Versioned diagnostic documentation and appendix; preserve the Task 8 deck."""
from pathlib import Path
import json,shutil,subprocess,zipfile
import pandas as pd
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from low_vol_diagnostic import ROOT,OUT

def main():
    d=pd.read_csv(OUT/'comparison.csv');overlap=pd.read_csv(OUT/'shortlist_overlap_summary.csv')
    table=d.copy()
    for c in table.columns:
        if c not in ['strategy','label']:table[c]=table[c].map(lambda v:f'{v:.3f}' if 'sharpe' in c else f'{v:.2%}')
    findings='''## Answers to the diagnostic questions

1. **Opportunity signals improved realized CAGR and Sharpe over matching risk-only selection, but not every metric.** C versus historical-only added 0.55 percentage points gross CAGR and 0.027 gross Sharpe; D added 2.17 points and 0.129. E versus forecast-only added 0.68 points and 0.058; F added 2.59 points and 0.189. At 25 bps the CAGR increments were 0.46, 2.07, 0.63 and 2.54 points respectively. C slightly lowered Precision@5; D had greater volatility and a worse maximum drawdown than historical-only. The LR opportunity signal showed the larger realized gain, but this is not proof of future incremental skill.

2. **Predicted volatility did not improve risk-only return or Sharpe.** Forecast-only versus historical-only had lower gross CAGR (7.62% versus 8.52%), lower 25-bps CAGR (7.14% versus 7.97%), lower gross/net Sharpe (0.482/0.448 versus 0.539/0.501), lower Precision@5 (40.91% versus 42.27%) and a slightly worse gross maximum drawdown (−19.96% versus −19.34%). It reduced portfolio volatility from 13.29% to 13.03% and average turnover from 51.12% to 43.87%. This is a tradeoff, not dominance.

3. **F is materially related to low-volatility selection, but is not an identical shortlist.** F shares an average 3.32 of five holdings (66.36%) with forecast-only, with identical sets in only 3 of 44 quarters. Against historical-only it shares 2.77 holdings (55.45%), with identical sets in 2 quarters. Relative to forecast-only, F's gross CAGR is 2.59 points higher and portfolio volatility 0.17 points lower, while turnover is 3.57 points higher. Thus the risk preference explains much of its holdings, while the opportunity component changes roughly one to two names per quarter and materially changes realized performance. “Substantially different” has no predeclared threshold here; the overlap does not establish economic independence or statistically reliable value.
'''
    limitations='''## Exploratory low-volatility diagnostic — added after Task 8

These two lambda=1 benchmarks were proposed after inspecting the 2015–2025 historical evaluation. They are exploratory; neither replaces the validation-selected lambda=0.75, changes the selected model, nor establishes a new preferred strategy. There are only 44 dependent quarterly decisions, shared shocks and repeated retrospective comparisons. No new statistical significance test, parameter search, model fitting or additional experiment was performed. The observed CAGR/Sharpe differences cannot establish reliable incremental opportunity-model skill.

The comparison separates risk-only ranking from opportunity-plus-risk ranking, but does not establish causality or covariance-aware risk management. Five equal-weight industries, monthly weight drift, revised source data and illustrative transaction costs remain the same limitations as before. Forecast-only risk reduces turnover slightly but does not dominate historical volatility. F remains substantially exposed to the same low-volatility preference; it should not be described as wholly distinct from a simple low-volatility strategy.

The original limitations, final reports, selected lambda and presentation remain preserved. This directory contains a versioned limitations document and updated presentation copy; the original 11 main slides remain unchanged.
'''
    (OUT/'diagnostic_report.md').write_text('# Pure low-volatility benchmarks — exploratory diagnostic\n\nEvaluation: January 2015–December 2025; 44 decisions from 31 December 2014 through 30 September 2025; 49 eligible industries at every decision, five holdings at 20% each. No missing dates or excluded candidates.\n\nHistorical-only chooses the five lowest 63-day volatilities. Forecast-only chooses the five lowest frozen XGBoost predicted volatilities. These are the existing average-percentile scoring rule at lambda=1; ties use industry identifier ascending. The opportunity term has exactly zero weight.\n\n'+table.to_markdown(index=False)+'\n\nVolatility and unqualified maximum drawdown above use gross monthly returns. Net drawdown is supplied separately. Turnover is average one-way quarterly turnover including initial cash-to-invested formation. Precision@5 uses strict next-quarter compounded industry outperformance over the market. Shortlist overlap below is contemporaneous shared holdings divided by five, not consecutive-quarter retention. Costs reuse the original multiplicative first-month debit and drifted holdings.\n\n'+overlap.to_markdown(index=False)+'\n\n'+findings+'\n'+limitations+'\n## Reproduce\n\n```bash\n.venv/bin/python src/low_vol_diagnostic.py\n.venv/bin/python src/report_low_vol_diagnostic.py\n.venv/bin/python -m unittest discover -s tests -v\n```\n\nOutputs are written only to results/diagnostic_low_volatility. See preservation_check.json and test_execution.log for verification. No new data downloads or model retraining are required.\n')
    (OUT/'limitations_updated.md').write_text((ROOT/'results/final/limitations.md').read_text()+'\n\n'+limitations)
    source=ROOT/'results/final/presentation/industry_rotation_presentation.pptx'
    prs=Presentation(source)
    # Update only the existing appendix limitation text in the versioned copy.
    for slide in prs.slides:
        if any(sh.has_text_frame and sh.text.startswith('Appendix T · Limitations') for sh in slide.shapes):
            body=next(sh for sh in slide.shapes if sh.has_text_frame and sh.text.startswith('Assumed mandate'))
            p=body.text_frame.add_paragraph();p.text='Post-hoc low-volatility diagnostic: incremental value remains uncertain';p.font.name='Arial';p.font.size=Pt(24);p.font.color.rgb=RGBColor.from_string('15304B')
            slide.notes_slide.notes_text_frame.text+='\n\n'+limitations
    def box(sl,text,x,y,w,h,size=22):
        sh=sl.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));sh.text_frame.word_wrap=True
        for i,line in enumerate(text.split('\n')):
            p=sh.text_frame.paragraphs[0] if i==0 else sh.text_frame.add_paragraph();p.text=line;p.font.name='Arial';p.font.size=Pt(size);p.font.color.rgb=RGBColor.from_string('15304B');p.space_after=Pt(8)
        return sh
    slide=prs.slides.add_slide(prs.slide_layouts[6]);box(slide,'Appendix K supplement · Pure low-volatility diagnostic',.5,.3,12.3,.8,30)
    cols=['Strategy','Gross CAGR','25-bps CAGR','Volatility','Gross Sharpe','Net Sharpe']
    rows=[]
    for r in d.itertuples():rows.append([{'low_vol_historical':'Historical only','low_vol_predicted':'Forecast only'}.get(r.strategy,r.strategy),f'{r.gross_cagr:.2%}',f'{r.net_cagr_25bps:.2%}',f'{r.annualized_volatility:.2%}',f'{r.gross_sharpe:.3f}',f'{r.net_sharpe_25bps:.3f}'])
    t=slide.shapes.add_table(7,6,Inches(.55),Inches(1.5),Inches(12.2),Inches(3.5)).table
    for i,row in enumerate([cols,*rows]):
        for j,value in enumerate(row):
            c=t.cell(i,j);c.text=value;c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string('15304B' if i==0 else 'EDF4F8')
            for p in c.text_frame.paragraphs:p.font.name='Arial';p.font.size=Pt(18);p.font.color.rgb=RGBColor.from_string('FFFFFF' if i==0 else '15304B')
    box(slide,'Exploratory: proposed after historical evaluation inspection.\nOpportunity improves realized CAGR/Sharpe; reliable future value is unproven.',.6,5.4,12,1.2,22)
    box(slide,'51  Source: diagnostic_low_volatility/comparison.csv · Jan 2015–Dec 2025 · original λ=0.75 unchanged',.55,7.02,12.2,.3,10)
    slide.notes_slide.notes_text_frame.text=findings+'\n'+limitations
    slide=prs.slides.add_slide(prs.slide_layouts[6]);box(slide,'Appendix K supplement · How different is F?',.5,.3,12.3,.8,30)
    box(slide,'F versus forecast-only: 3.32 / 5 holdings shared (66.36%)\nIdentical shortlists: 3 of 44 quarters\nF versus historical-only: 2.77 / 5 shared (55.45%)\n\nForecast-only lowers turnover, but trails historical-only on CAGR and Sharpe.\nF retains a strong low-volatility preference; opportunity changes the shortlist.\nPost-hoc comparison: no claim of statistically reliable incremental skill.',.65,1.5,12,5,25)
    box(slide,'52  Sources: shortlist_overlap_summary.csv; comparison.csv · Exploratory diagnostic',.55,7.02,12.2,.3,10)
    slide.notes_slide.notes_text_frame.text=findings+'\n'+limitations
    target=OUT/'industry_rotation_diagnostic_appendix.pptx';prs.save(target)
    with zipfile.ZipFile(source) as a,zipfile.ZipFile(target) as b:
        for i in range(1,12):
            for member in [f'ppt/slides/slide{i}.xml',f'ppt/notesSlides/notesSlide{i}.xml']:assert a.read(member)==b.read(member),member
    converter=shutil.which('soffice')
    if not converter:raise RuntimeError('soffice required for PDF export')
    result=subprocess.run([converter,'--headless','--convert-to','pdf','--outdir',str(OUT),str(target)],capture_output=True,text=True,check=True)
    (OUT/'pdf_export.log').write_text(result.stdout+result.stderr)
    assert target.with_suffix('.pdf').exists()
    print('Updated copy: 11 unchanged main slides; 41 appendix slides. Original preserved.')
if __name__=='__main__':main()
