"""Synthetic paired sampling, deterministic rankings and attribution tests."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from robustness_analysis import block_indices,bootstrap_statistics,contribution,baseline_rank,logit_decomposition


class RobustnessTests(unittest.TestCase):
    def test_bootstrap_reproducible(self):
        np.testing.assert_array_equal(block_indices(44,4),block_indices(44,4))
        self.assertFalse(np.array_equal(block_indices(44,4,seed=42),block_indices(44,4,seed=43)))

    def test_consecutive_blocks_and_bounds(self):
        for length in [2,4,8]:
            idx=block_indices(44,length,100)
            self.assertEqual(idx.shape,(100,44));self.assertTrue(((idx>=0)&(idx<44)).all())
            for start in range(0,44,length):
                np.testing.assert_array_equal(np.diff(idx[:,start:min(start+length,44)],axis=1),1)

    def test_months_preserved_and_paired(self):
        idx=block_indices(8,2,10);values=np.arange(24).reshape(8,3)
        sampled=values[idx]
        np.testing.assert_array_equal(np.diff(sampled,axis=2),1)
        np.testing.assert_array_equal((values+100)[idx]-sampled,100)

    def test_identical_strategies_zero_difference(self):
        x=np.arange(24).reshape(8,3)/1000-.005;rf=np.full_like(x,.001)
        idx=block_indices(8,2,100)
        a=bootstrap_statistics(x,rf,idx);b=bootstrap_statistics(x,rf,idx)
        for metric in a:np.testing.assert_array_equal(a[metric]-b[metric],0)

    def test_attribution(self):
        returns=np.array([.1,-.2,.3,.1,0])
        self.assertAlmostEqual(contribution(returns).sum(),returns.mean())
        self.assertAlmostEqual(contribution(returns)[1],-.04)

    def test_deterministic_baselines_and_future_independence(self):
        f=pd.DataFrame({'decision_date':pd.Timestamp('2000-03-31'),'industry':[f'I{i:02}' for i in range(49)],'momentum_12_1':.2,'momentum_6m':.1,'volatility_63d':.2})
        for rule in ['momentum_12_1','risk_adjusted_momentum']:
            before=baseline_rank(f.sample(frac=1,random_state=42),rule)
            self.assertEqual(before[before.selected].industry.tolist(),[f'I{i:02}' for i in range(5)])
            f['future_return']=100
            pd.testing.assert_frame_equal(before,baseline_rank(f.sample(frac=1,random_state=42),rule))
        f.loc[0,'volatility_63d']=0
        with self.assertRaises(ValueError):baseline_rank(f,'risk_adjusted_momentum')

    def test_logit_decomposition_and_metadata_independence(self):
        f=pd.DataFrame({'momentum_6m':np.arange(20)/20,'industry':['A','B']*10})
        transformer=ColumnTransformer([('numeric',StandardScaler(),['momentum_6m']),('industry',OneHotEncoder(sparse_output=False),['industry'])])
        model=Pipeline([('preprocess',transformer),('classifier',LogisticRegression())]).fit(f,np.array([0,1,1,0]*5))
        model.opportunity_features_=list(f.columns)
        terms,intercept,logits=logit_decomposition(model,f)
        np.testing.assert_allclose(terms.sum(axis=1)+intercept,logits,atol=1e-12)
        f['future_return']=1000
        changed=logit_decomposition(model,f)
        np.testing.assert_array_equal(changed[0],terms)


if __name__=='__main__':unittest.main()
