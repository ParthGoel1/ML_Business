"""Synthetic scoring and alignment checks, plus recorded experiment integrity."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from risk_aware_selection import align,score,percentile,choose,KEYS,INPUTS


def sample():
    return pd.DataFrame({'decision_date':pd.Timestamp('2000-03-31'),'industry':[f'I{i:02}' for i in range(49)],
        'momentum_6m':np.arange(49)/100,'predicted_probability':np.arange(49)/49,
        'volatility_63d':np.arange(1,50)/100,'predicted_volatility':np.arange(1,50)/110})


class RiskAwareTests(unittest.TestCase):
    def test_one_to_one_alignment(self):
        f=sample(); self.assertEqual(len(align(f,f,f,1)),49)
        for bad in [f.iloc[1:],pd.concat([f,f.iloc[:1]])]:
            with self.assertRaises(ValueError): align(f,bad,f,1)

    def test_invalid_predictions(self):
        for column,value in [('predicted_probability',1.1),('predicted_volatility',0),('volatility_63d',np.nan)]:
            f=sample();f.loc[0,column]=value
            with self.assertRaises(ValueError): align(f,f,f,1)

    def test_percentiles_and_ties(self):
        np.testing.assert_allclose(percentile(pd.Series([1,2,2,4])),[0,.5,.5,1])
        np.testing.assert_allclose(percentile(pd.Series([1,2,2,4]),False),[1,.5,.5,0])

    def test_weighted_score(self):
        rows=score(sample(),.25).query("strategy=='C'").set_index('industry')
        self.assertAlmostEqual(rows.loc['I48','combined_score'],.75)
        self.assertAlmostEqual(rows.loc['I00','combined_score'],.25)

    def test_five_unique_and_tie_break(self):
        result=score(sample(),.5)
        self.assertTrue(result[result.selected].groupby('strategy').industry.nunique().eq(5).all())
        self.assertEqual(result.query("strategy=='C' and selected").industry.tolist(),[f'I{i:02}' for i in range(5)])

    def test_zero_matches_opportunity_only(self):
        f=sample(); f.loc[:9,'momentum_6m']=.5
        result=score(f,0)
        for base,others in [('A','CE'),('B','DF')]:
            expected=result.query('strategy==@base').industry.tolist()
            for other in others: self.assertEqual(result.query('strategy==@other').industry.tolist(),expected)

    def test_future_outcomes_cannot_change_scores(self):
        f=sample();before=score(f,.25)
        f['target_outperformance']=1; f['target_volatility_3m']=100;f['future_industry_return_3m']=-.99
        pd.testing.assert_frame_equal(before,score(f,.25))

    def test_shared_weight_selection_and_tie_break(self):
        rows=pd.DataFrame([{'risk_weight':w,'strategy':s,'sharpe_ratio':1.0 if w>0 else 10.0} for w in [0,.1,.25,.5,.75] for s in 'CDEF'])
        self.assertEqual(choose(rows),.1)
        rows.loc[rows.risk_weight.eq(.25),'sharpe_ratio']=1.1
        self.assertEqual(choose(rows),.25)

    def test_invalid_lambda_and_duplicate_scores(self):
        with self.assertRaises(ValueError): score(sample(),-1)
        with self.assertRaises(ValueError): score(pd.concat([sample(),sample().iloc[:1]]),.1)

    def test_risk_direction(self):
        r=score(sample(),.75).query("strategy=='F'")
        self.assertEqual(r.iloc[0].industry,'I00')
        self.assertEqual(r.iloc[0].risk_attractiveness_percentile,1)


if __name__=='__main__': unittest.main()
