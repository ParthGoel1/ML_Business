"""Risk-only invariance and accounting checks for the exploratory extension."""
from pathlib import Path
import sys,unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from low_vol_diagnostic import risk_only_scores,overlaps,ROOT,OUT
from risk_aware_selection import score
from test_risk_aware_selection import sample
class LowVolDiagnosticTests(unittest.TestCase):
    def test_direct_bottom_five_and_ties(self):
        f=sample();f['volatility_63d']=.2
        s=risk_only_scores(f)
        self.assertEqual(s.query("strategy=='low_vol_historical' and selected").industry.tolist(),['I00','I01','I02','I03','I04'])
        self.assertEqual(s.query("strategy=='low_vol_predicted' and selected").industry.tolist(),['I00','I01','I02','I03','I04'])
    def test_opportunity_and_outcomes_do_not_change_rankings(self):
        f=sample();a=risk_only_scores(f)
        f['momentum_6m']=-f.momentum_6m*10;f['predicted_probability']=1-f.predicted_probability
        f['target_outperformance']=1;f['future_industry_return_3m']=100
        b=risk_only_scores(f)
        pd.testing.assert_frame_equal(a[['strategy','industry','rank','combined_score']],b[['strategy','industry','rank','combined_score']])
    def test_lambda_one_equivalence(self):
        s=score(sample(),1)
        for a,b in [('C','D'),('E','F')]:
            self.assertEqual(s.query('strategy==@a').industry.tolist(),s.query('strategy==@b').industry.tolist())
    def test_overlap_definition(self):
        a=pd.DataFrame({'strategy':['X']*5,'decision_date':['2000-03-31']*5,'industry':list('abcde')})
        b=a.assign(strategy='Y',industry=list('cdefg'))
        r=overlaps(a,b).iloc[0];self.assertEqual(r.common_holdings,3);self.assertEqual(r.overlap_fraction,.6)
    def test_actual_coverage_selection_and_costs(self):
        ranks=pd.read_csv(OUT/'rankings.csv');self.assertEqual(ranks.decision_date.nunique(),44)
        self.assertTrue(ranks.groupby(['strategy','decision_date']).size().eq(49).all())
        for s,col in [('low_vol_historical','volatility_63d'),('low_vol_predicted','predicted_volatility')]:
            for _,g in ranks[ranks.strategy.eq(s)].groupby('decision_date'):
                self.assertEqual(g[g.selected].industry.tolist(),g.sort_values([col,'industry']).head(5).industry.tolist())
        monthly=pd.read_csv(OUT/'monthly_portfolio_returns.csv');turn=pd.read_csv(OUT/'turnover.csv')
        self.assertTrue(monthly.groupby('strategy').size().eq(132).all())
        self.assertEqual(monthly.date.min(),'2015-01-31');self.assertEqual(monthly.date.max(),'2025-12-31')
        for (s,d),g in monthly.groupby(['strategy','decision_date']):
            g=g.sort_values('date');t=turn[turn.strategy.eq(s)&turn.decision_date.eq(d)].one_way_turnover.iloc[0]
            self.assertAlmostEqual(g.net_return_25bps.iloc[0],(1-.0025*t)*(1+g.gross_return.iloc[0])-1)
            np.testing.assert_allclose(g.net_return_25bps.iloc[1:],g.gross_return.iloc[1:])
    def test_frozen_comparisons(self):
        old=pd.read_csv(ROOT/'results/risk_aware/portfolio_performance.csv').query("strategy in ['C','D','E','F']").reset_index(drop=True)
        new=pd.read_csv(OUT/'performance.csv').query("strategy in ['C','D','E','F']")[old.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(old,new,check_exact=False,rtol=1e-12,atol=1e-12)
if __name__=='__main__':unittest.main()
