"""Synthetic tests for risk contracts, forecasting and losses."""
from pathlib import Path
import sys
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train_risk_models import TARGET,VOL,manifest,matrix,positive,partition,candidates,fit,forecast,ranked,metrics


def sample():
    rng=np.random.default_rng(42)
    frame=pd.DataFrame({f:rng.uniform(.1,.4,98) for f in manifest()['risk_features'] if f!='industry'})
    frame['industry']=[f'I{i:02}' for i in range(49)]*2
    frame['decision_date']=pd.to_datetime(['2000-03-31']*49+['2000-06-30']*49)
    frame['target_start_date']=frame.decision_date+pd.Timedelta(days=1)
    frame['target_end_date']=frame.decision_date+pd.offsets.MonthEnd(3)
    frame['split']='train'; frame['eligible_risk']=True
    frame[TARGET]=.7*frame.volatility_63d+.1
    return frame


class RiskTests(unittest.TestCase):
    def test_manifest_grid(self):
        grid=candidates()
        self.assertEqual(len(grid),22)
        self.assertEqual(len([c for c in grid if c['family']=='xgboost']),16)
        for c in grid: self.assertTrue(set(c['features'])<=set(manifest()['risk_features']))
        self.assertEqual(len(manifest()['risk_features']),8)

    def test_forbidden_inputs(self):
        for field in manifest()['prohibited_model_inputs']:
            with self.assertRaises(ValueError): matrix(sample(),VOL+[field])

    def test_log_invalid(self):
        np.testing.assert_allclose(np.log(positive([1,np.e])),[0,1])
        for value in [0,-1,np.nan,np.inf]:
            with self.assertRaises(ValueError): positive([value])
            frame=sample(); frame.loc[0,VOL[0]]=value
            with self.assertRaises(ValueError): matrix(frame,VOL)

    def test_temporal_filter(self):
        frame=sample(); frame.loc[0,'eligible_risk']=False
        self.assertEqual(len(partition(frame,['train'])),97)
        self.assertEqual(len(partition(frame,['validation'])),0)
        frame.loc[1,'target_end_date']=pd.Timestamp('2010-01-31')
        with self.assertRaises(ValueError): partition(frame,['train'])

    def test_no_evaluation_fit(self):
        frame=sample(); frame['split']='historical_evaluation'
        with self.assertRaises(ValueError): fit(candidates()[2],frame,['historical_evaluation'])
        with self.assertRaises(ValueError): fit(candidates()[2],frame,['train'])

    def test_no_2026_outcomes(self):
        frame=sample(); frame['split']='historical_evaluation'; frame['target_end_date']=pd.Timestamp('2026-01-31')
        with self.assertRaises(ValueError): partition(frame,['historical_evaluation'])

    def test_persistence(self):
        frame=sample()
        for c in candidates()[:2]: np.testing.assert_array_equal(forecast(c,None,frame),frame[c['features'][0]])

    def test_losses(self):
        frame=pd.DataFrame({'actual_volatility':[1.,2.], 'predicted_volatility':[2.,2.], 'decision_date':['2000-03-31']*2})
        result=metrics(frame)
        self.assertAlmostEqual(result['mae'],.5)
        self.assertAlmostEqual(result['rmse'],np.sqrt(.5))
        self.assertAlmostEqual(result['qlike'],(.25-np.log(.25)-1)/2)
        self.assertAlmostEqual(result['mean_prediction_error'],.5)
        self.assertEqual(result['mae_percentage_points'],50)
        frame['predicted_volatility']=frame.actual_volatility
        self.assertEqual(metrics(frame)['qlike'],0)
        frame.loc[0,'actual_volatility']=0
        with self.assertRaises(ValueError): metrics(frame)

    def test_ranks_and_full_universe(self):
        frame=sample().sample(frac=1,random_state=4)
        pred=ranked(frame,np.ones(98),'test')
        for _,g in pred.groupby('decision_date'):
            self.assertEqual(g.sort_values('predicted_risk_rank').industry.tolist(),sorted(g.industry))
            self.assertEqual(len(g[g.predicted_risk_rank<=5]),5)
            self.assertEqual(len(g[g.predicted_risk_rank>=45]),5)
        with self.assertRaises(ValueError): ranked(frame.iloc[1:],np.ones(97),'test')
        with self.assertRaises(ValueError): ranked(pd.concat([frame,frame.iloc[:1]]),np.ones(99),'test')

    def test_frozen_forecasts_reload_and_target_perturbation(self):
        frame=sample()
        for c in [candidates()[2],candidates()[3],candidates()[6],candidates()[-1]]:
            c={**c,'parameters':dict(c['parameters'])}
            if c['family']=='xgboost': c['parameters']['n_estimators']=5
            model=fit(c,frame,['train']); before=forecast(c,model,frame)
            self.assertTrue(np.isfinite(before).all() and (before>0).all())
            altered=frame.copy(); altered[TARGET]*=100
            np.testing.assert_array_equal(before,forecast(c,model,altered))
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'model.joblib'; joblib.dump(model,path)
                np.testing.assert_array_equal(before,forecast(c,joblib.load(path),frame))
            if c.get('ridge'):
                np.testing.assert_allclose(model.named_steps['scale'].mean_,np.log(frame[VOL]).mean())


if __name__=='__main__': unittest.main()
