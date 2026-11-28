"""CPU-only unit tests. Execute: python -m unittest discover -s tests -p 'test_phase19_c00_diagnostics.py' -v"""
import unittest
import numpy as np
from adapter.reference_regression_diagnostics import (
    Metrics,stitch_hour,train_climatology_forecast,skill,bootstrap_months)


class MetricsTests(unittest.TestCase):
    def test_perfect_predictions_all_thresholds(self):
        y=np.array([0,.4,.5,.7,1.0],dtype=np.float32)
        m=np.ones_like(y,dtype=bool)
        x=Metrics();x.add(y,y,m)
        self.assertEqual(x.summary()['mse'],0)
        self.assertEqual(x.summary()['echo_pixels'],4)
        for row in x.thresholds():
            self.assertEqual(row['fp'],0)
            self.assertEqual(row['fn'],0)
            self.assertEqual(row['csi'],1)

    def test_invalid_pixels_not_misclassified(self):
        y=np.array([0,.4,.8],dtype=np.float32)
        p=np.array([.1,.3,999.],dtype=np.float32)
        m=np.array([True,True,False])
        x=Metrics();x.add(y,p,m)
        self.assertEqual(x.summary()['valid_pixels'],2)
        self.assertAlmostEqual(x.summary()['mse'],.01,places=5)
        row=x.thresholds()[0]
        self.assertEqual((row['tp'],row['fp'],row['fn'],row['tn']),(0,0,1,1))
        self.assertEqual(row['far_false_alarm_ratio'],None)

    def test_threshold_float32_35(self):
        # Stored .7 is the float32 representation and must be counted at 35 dBZ.
        y=np.array([.7,.8],dtype=np.float32)
        p=np.array([.7,.8],dtype=np.float32)
        m=np.ones_like(y,dtype=bool)
        x=Metrics();x.add(y,p,m)
        by35=x.thresholds()[3]
        self.assertEqual(by35['tp'],2)
        self.assertEqual(x.classes()[5]['valid_pixels'],1)  # class .8
        self.assertEqual(x.classes()[4]['valid_pixels'],1)  # class .7

    def test_merge_equals_joint_metrics(self):
        y=np.array([0,.4,.8,1.],dtype=np.float32)
        p=np.array([0,.2,.9,.8],dtype=np.float32)
        m=np.ones(4,dtype=bool)
        left=Metrics();left.add(y[:2],p[:2],m[:2])
        right=Metrics();right.add(y[2:],p[2:],m[2:])
        left.merge(right)
        joint=Metrics();joint.add(y,p,m)
        self.assertAlmostEqual(left.summary()['mse'],joint.summary()['mse'])
        self.assertEqual(left.thresholds(),joint.thresholds())

    def test_zero_baseline_identity(self):
        y=np.array([0,.4,1.],dtype=np.float32)
        m=np.ones_like(y,dtype=bool)
        z=Metrics();z.add(y,np.zeros_like(y),m)
        self.assertAlmostEqual(z.summary()['mse'],float(np.mean(y.astype(float)**2)))
        self.assertAlmostEqual(skill(z.summary()['mse'],z.summary()['mse']),0)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        rows=[0,8,16,24,32,38]
        cols=[0,8,16,24,32,40,48,52]
        self.r=np.array([rr for rr in rows for _ in cols])
        self.c=np.array([cc for _ in rows for cc in cols])
        self.grid=np.zeros((70,84),dtype=np.float32)
        self.grid[25:35,26:40]=.8
        self.mask=np.ones((70,84),dtype=bool)
        self.mask[10:15,10:15]=False
        self.y=np.stack([self.grid[rr:rr+32,cc:cc+32][None] for rr,cc in zip(self.r,self.c)])
        self.m=np.stack([self.mask[rr:rr+32,cc:cc+32][None] for rr,cc in zip(self.r,self.c)])

    def test_stitch_recovers_original(self):
        p=self.y.copy()
        mosaic=stitch_hour(self.y,self.m,self.r,self.c,p)
        np.testing.assert_array_equal(mosaic['target'],self.grid)
        np.testing.assert_array_equal(mosaic['mask'],self.mask)
        np.testing.assert_allclose(mosaic['pred'],self.grid,rtol=0,atol=1e-7)
        self.assertEqual(int((mosaic['count']==0).sum()),0)
        self.assertTrue((mosaic['count']>1).any())
        self.assertLess(int(self.mask.sum()),int(self.m.sum()))

    def test_inconsistent_overlap_detected(self):
        y=self.y.copy()
        y[1,0,10,10]=.4
        with self.assertRaises(ValueError):stitch_hour(y,self.m,self.r,self.c)

    def test_train_spatial_forecast(self):
        p=train_climatology_forecast(self.grid,self.r,self.c)
        np.testing.assert_array_equal(p,self.y)


class BootstrapTests(unittest.TestCase):
    def test_exploratory_month_ci_deterministic(self):
        base=1704067200
        rows=[]
        for i in range(6):
            rows.append(dict(timestamp_utc=base+i*31*86400,
              unique_model_sq=float(i+1),unique_zero_sq=2*float(i+1)))
        a=bootstrap_months(rows,42,100,'unique')
        b=bootstrap_months(rows,42,100,'unique')
        self.assertEqual(a,b)
        self.assertEqual(a['status'],'exploratory')
        self.assertAlmostEqual(a['skill_ci95'][0],.5)
        self.assertAlmostEqual(a['skill_ci95'][1],.5)

if __name__=='__main__':unittest.main()
