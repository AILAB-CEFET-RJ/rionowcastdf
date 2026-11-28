"""Pure-NumPy score science tests. Run from the rionowcastdf repository root."""
import csv,io,unittest
import numpy as np
from adapter.reference_score_diagnostics import (
    ScoreAccumulator,curves_from_counts,contingency_row,from_legacy_histogram)

class ScoreScienceTests(unittest.TestCase):
    def test_perfect_classifier(self):
        y=np.array([0,0,.4,.8],dtype=np.float32)
        p=np.array([-.2,.1,.5,.7],dtype=np.float32)
        a=ScoreAccumulator()
        a.add(y,p,np.ones(4,dtype=bool))
        x=a.report()['event_results']['20']
        self.assertEqual(x['observed_events'],2)
        self.assertAlmostEqual(x['auroc_binned'],1.0)
        self.assertAlmostEqual(x['average_precision_binned'],1.0)
        row=next(r for r in x['score_sweep_exact'] if r['score_threshold']==.4)
        self.assertEqual((row['tp'],row['fp'],row['fn'],row['tn']),(2,0,0,2))
        self.assertAlmostEqual(row['csi'],1)
        self.assertEqual(a.report()['total_valid_pixels'],4)

    def test_constant_classifier(self):
        a=ScoreAccumulator()
        a.add(np.array([0,0,.4,0],dtype=np.float32),
              np.array([.01,.01,.01,.01],dtype=np.float32),
              np.ones(4,dtype=bool))
        x=a.report()['event_results']['20']
        self.assertAlmostEqual(x['auroc_binned'],0.5)
        self.assertAlmostEqual(x['average_precision_binned'],0.25)
        self.assertAlmostEqual(x['prevalence'],0.25)
        self.assertEqual(x['best_csi_in_predeclared_sweep']['predicted_positive'],4)

    def test_reverse_classifier(self):
        a=ScoreAccumulator()
        a.add(np.array([.4,.6,0,0],dtype=np.float32),
              np.array([.1,.15,.9,.95],dtype=np.float32),
              np.ones(4,dtype=bool))
        x=a.report()['event_results']['20']
        self.assertAlmostEqual(x['auroc_binned'],0.0)
        self.assertLess(x['average_precision_binned'],.5)

    def test_mask_and_no_positives(self):
        a=ScoreAccumulator()
        a.add(np.array([.4,0,1],dtype=np.float32),
              np.array([.9,0,float('nan')],dtype=np.float32),
              np.array([True,True,False]))
        x=a.report()['event_results']['45']
        self.assertEqual(x['observed_events'],0)
        self.assertIsNone(x['auroc_binned'])
        self.assertIsNone(x['average_precision_binned'])
        self.assertEqual(a.report()['total_valid_pixels'],2)
        self.assertEqual(a.report()['event_results']['20']['observed_events'],1)

    def test_exact_cutoff_float32_boundaries(self):
        a=ScoreAccumulator()
        a.add(np.array([.4,0,.5],dtype=np.float32),
              np.array([.0,.005,.01],dtype=np.float32),
              np.ones(3,dtype=bool))
        x=a.report()['event_results']['20']
        row=next(r for r in x['score_sweep_exact'] if r['score_threshold']==.005)
        # Float32 cutoff and predictions are quantized identically, so .005 is included.
        self.assertEqual((row['tp'],row['fp'],row['fn'],row['tn']),(1,1,1,0))

    def test_mask_ignores_missing_values(self):
        a=ScoreAccumulator()
        a.add(np.array([.4,0],dtype=np.float32),
              np.array([0,np.nan],dtype=np.float32),np.array([True,False]))
        self.assertEqual(a.report()['total_valid_pixels'],1)
        with self.assertRaises(ValueError):
            a.add(np.array([.4],dtype=np.float32),
                  np.array([np.nan],dtype=np.float32),np.array([True]))

    def test_multiple_batches_additivity(self):
        y=np.array([0,.4,.5,0,.8],dtype=np.float32)
        p=np.array([.1,.04,.03,-.1,.2],dtype=np.float32)
        all_=ScoreAccumulator();all_.add(y,p,np.ones(5,dtype=bool))
        parts=ScoreAccumulator();parts.add(y[:2],p[:2],np.ones(2,dtype=bool))
        parts.add(y[2:],p[2:],np.ones(3,dtype=bool))
        for t in ('20','30','40'):
            self.assertEqual(all_.report()['event_results'][t]['score_sweep_exact'],
                             parts.report()['event_results'][t]['score_sweep_exact'])
        self.assertTrue(np.array_equal(all_.total_hist,parts.total_hist))

    def test_legacy_histogram_validation(self):
        rows=[]
        for i in range(3):
            rows.append({'start':str(-.005+.005*i),'end':str(.005*i),
                         'all_valid':str([2,2,1][i]),
                         'with_echo':str([0,1,1][i]),
                         'no_echo':str([2,1,0][i])})
        r=from_legacy_histogram(rows)
        self.assertEqual(r['positive_count'],2)
        self.assertEqual(r['negative_count'],3)
        self.assertAlmostEqual(r['prevalence'],.4)
        rows[0]['all_valid']='99'
        with self.assertRaises(ValueError):from_legacy_histogram(rows)

    def test_roc_undefined_when_single_class(self):
        r=curves_from_counts(np.zeros(4,dtype=int),np.ones(4,dtype=int),0,.1)
        self.assertIsNone(r['auroc'])
        self.assertIsNone(r['average_precision'])
        self.assertEqual(r['positive_count'],0)

    def test_contingency_empty_predictions(self):
        r=contingency_row(0,0,100,900,.4)
        self.assertEqual(r['csi'],0.0)
        self.assertIsNone(r['precision'])
        self.assertIsNone(r['far_false_alarm_ratio'])
        self.assertEqual(r['pod_recall'],0)

    def test_histogram_overflow_reported(self):
        a=ScoreAccumulator()
        a.add(np.array([0,.4],dtype=np.float32),
              np.array([-100,100],dtype=np.float32),np.ones(2,dtype=bool))
        r=a.report()
        self.assertEqual(r['out_of_histogram_range'],{'below':1,'above_or_equal':1})
        self.assertEqual(r['total_valid_pixels'],2)

if __name__=='__main__':unittest.main()
