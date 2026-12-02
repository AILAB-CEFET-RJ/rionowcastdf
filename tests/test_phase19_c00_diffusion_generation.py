"""CPU-only contract, mosaic, streaming metric, and checkpoint tests."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT))
from adapter.reference_generation_metrics import RunningScores,reconstruct_hour


def module_at(name,relative):
    spec=importlib.util.spec_from_file_location(name,ROOT/relative)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


class GenerationMetricsTests(unittest.TestCase):
    def setUp(self):
        self.anchors=[(r,c) for r in (0,8,16,24,32,38) for c in (0,8,16,24,32,40,48,52)]
    def test_mosaic_mean_preserves_constant(self):
        p=np.zeros((48,1,32,32),dtype='f4')
        for i in range(48):p[i]=i
        a,n=reconstruct_hour(p,np.array([r for r,c in self.anchors]),np.array([c for r,c in self.anchors]))
        self.assertEqual(a.shape,(1,70,84))
        self.assertEqual(int(n[0,16,24]),12)
        self.assertAlmostEqual(float(a[0,16,24]),float(np.mean([i for i,(r,c) in enumerate(self.anchors) if r<=16<r+32 and c<=24<c+32])))
    def test_mosaic_categorical_exact(self):
        orig=np.zeros((1,70,84),dtype='f4')
        orig[:,20:25,30:35]=0.4
        p=np.stack([orig[:,r:r+32,c:c+32] for r,c in self.anchors])
        a,count=reconstruct_hour(p,np.array([r for r,c in self.anchors]),np.array([c for r,c in self.anchors]),categorical=True)
        self.assertTrue(np.array_equal(a[count>0],orig[count>0]))
    def test_mosaic_detects_disagreement(self):
        p=np.zeros((48,1,32,32),dtype='f4');p[1]=1
        with self.assertRaises(ValueError):reconstruct_hour(p,np.array([r for r,c in self.anchors]),np.array([c for r,c in self.anchors]),categorical=True)
    def test_mosaic_detects_duplicate_anchor(self):
        anchors=self.anchors.copy();anchors[-1]=anchors[0]
        with self.assertRaises(ValueError):reconstruct_hour(np.zeros((48,1,32,32)),np.array([r for r,c in anchors]),np.array([c for r,c in anchors]))
    def test_thresholds_and_mask(self):
        t=np.array([0.,.4,.6,.8,0.],dtype='f4').reshape(1,1,1,5)
        p=np.array([.1,.5,.2,.9,100.],dtype='f4').reshape(1,1,1,5)
        m=np.array([1,1,1,1,0],dtype=bool).reshape(1,1,1,5)
        score=RunningScores();score.update('x',p,t,m)
        d=score.report()['x']
        self.assertEqual(d['count'],4)
        self.assertEqual(d['echo_count'],3)
        self.assertEqual(d['thresholds']['20']['tp'],2)
        self.assertEqual(d['thresholds']['20']['fn'],1)
        self.assertEqual(d['thresholds']['40']['tp'],1)
        self.assertEqual(d['thresholds']['40']['fp'],0)
        self.assertAlmostEqual(d['mse'],(.1**2+.1**2+.4**2+.1**2)/4,places=6)
    def test_progress_roundtrip(self):
        a=RunningScores();a.update('m',np.ones((1,1,2)),np.zeros((1,1,2)),np.ones((1,1,2),bool))
        b=RunningScores(a.data);b.update('m',np.ones((1,1,2)),np.zeros((1,1,2)),np.ones((1,1,2),bool))
        self.assertEqual(b.report()['m']['count'],4)
    def test_empty_mask_does_not_add_statistics(self):
        a=RunningScores();a.update('empty',np.zeros((2,)),np.zeros((2,)),np.zeros((2,),bool))
        self.assertEqual(a.report(),{})


class CheckpointTests(unittest.TestCase):
    def test_regression_and_diffusion_contract(self):
        m=module_at('phase19_pair_for_tests','scripts/19_verify_c00_diffusion_pair.py')
        fp='mock_fp'
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'c.pt'
            d=dict(schema='c00-full-training-v1',experiment='C00',stage='regression',
                   reference_fingerprint=fp,run_kind='full',epoch_completed=True,
                   model_channels=64,model_state={'w':torch.ones(2)})
            torch.save(d,path)
            x=m.load_model_state(path,'regression',fp)
            self.assertEqual(x['model_channels'],64)
            with self.assertRaises(ValueError):m.load_model_state(path,'diffusion',fp,'sha')
            d['stage']='diffusion';d['regression_checkpoint_sha256']='abc';torch.save(d,path)
            self.assertEqual(m.load_model_state(path,'diffusion',fp,'abc')['stage'],'diffusion')
            with self.assertRaises(ValueError):m.load_model_state(path,'diffusion',fp,'wrong')
    def test_eval_cli_rejects_invalid_limits(self):
        m=module_at('phase19_gen_for_tests','scripts/19_evaluate_c00_generation.py')
        with self.assertRaises(SystemExit):m.parse_args(['--regression-checkpoint','a','--diffusion-checkpoint','b','--output-dir','c','--max-hours','-1'])
        args=m.parse_args(['--regression-checkpoint','a','--diffusion-checkpoint','b','--output-dir','c','--max-hours','0'])
        self.assertEqual(args.max_hours,0)
        self.assertFalse(hasattr(args,'split'))
    def test_full_regression_crosscheck(self):
        m=module_at('phase19_gen_reference_crosscheck','scripts/19_evaluate_c00_generation.py')
        expected=dict(patch_regression=dict(count=706116268,echo_count=9268621,mse=0.003104215389453141),
                      unique_regression=dict(count=84455368,echo_count=1178803,mse=0.0032575563028583673))
        self.assertEqual(m.verify_full_regression_reference(expected)['status'],'PASS')
        expected['patch_regression']['echo_count']+=1
        with self.assertRaises(RuntimeError):m.verify_full_regression_reference(expected)

    def test_atomic_json(self):
        m=module_at('phase19_gen_atomic','scripts/19_evaluate_c00_generation.py')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'nested'/'state.json';m.atomic_json(path,{'v':12})
            self.assertEqual(__import__('json').loads(path.read_text())['v'],12)

if __name__=='__main__':unittest.main()
