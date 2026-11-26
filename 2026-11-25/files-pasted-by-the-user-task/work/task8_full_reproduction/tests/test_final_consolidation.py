"""Consolidation integrity: source alignment and unchanged decision scope."""
import json
import unittest
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
FINAL=ROOT/'results/final'
class FinalConsolidationTests(unittest.TestCase):
    def test_universe(self):
        d=pd.read_csv(FINAL/'industry_dictionary.csv')
        self.assertEqual(len(d),49)
        self.assertEqual(set(d.industry),set(pd.read_csv(ROOT/'data/processed/industry_returns_monthly.csv',nrows=0).columns)-{'date'})
    def test_feature_membership(self):
        d=pd.read_csv(FINAL/'feature_dictionary.csv')
        self.assertEqual(d.feature.nunique(),15)
        self.assertEqual([int(d[c].sum()) for c in ['available_opportunity','available_risk','selected_opportunity','selected_risk']],[13,8,8,3])
    def test_strategy_sources(self):
        d=pd.read_csv(FINAL/'final_strategy_performance.csv')
        self.assertEqual(len(d),33)
        self.assertEqual(d.strategy.nunique(),11)
        self.assertFalse(d.duplicated(['strategy','cost_bps']).any())
        source=pd.read_csv(ROOT/'results/risk_aware/portfolio_performance.csv')
        pd.testing.assert_frame_equal(d[d.strategy.isin(source.strategy)][source.columns].reset_index(drop=True),source,check_dtype=False)
    def test_exploratory_turnover(self):
        d=pd.read_csv(FINAL/'final_strategy_performance.csv').query("category=='exploratory'")
        self.assertTrue(d.average_quarterly_turnover.between(0,1).all())
    def test_source_checksums(self):
        import hashlib
        for r in pd.read_csv(FINAL/'dataset_summary.csv').itertuples():
            self.assertEqual(r.sha256,hashlib.sha256((ROOT/'data/processed'/f'{r.dataset}.csv').read_bytes()).hexdigest())
    def test_deck_structure(self):
        d=json.loads((FINAL/'presentation/deck_manifest.json').read_text())
        self.assertEqual(d['main_slides'],11)
        self.assertEqual(sum(x['seconds'] for x in d['slides'][:11]),720)
        self.assertTrue(all(x['source'] for x in d['slides']))
    def test_worked_dates(self):
        d=pd.read_csv(FINAL/'worked_shortlist_comparison.csv')
        s=d[d.selected]
        self.assertEqual(set(s.decision_date),{'2014-12-31','2019-12-31','2021-12-31'})
        self.assertTrue(s.groupby(['decision_date','strategy']).size().eq(5).all())
if __name__=='__main__':unittest.main()
