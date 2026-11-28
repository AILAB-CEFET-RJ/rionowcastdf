"""Contract-level CPU tests, no dataset or GPU access required."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('phase19_train', ROOT/'scripts/19_train_c00.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

class ProtocolTests(unittest.TestCase):
    def test_hour_sampler_exact_coverage_and_order(self):
        a=list(mod.EpochHourSampler(48*7,42,0))
        self.assertEqual(len(a),336)
        self.assertEqual(set(a),set(range(336)))
        self.assertEqual(a,list(mod.EpochHourSampler(48*7,42,0)))
        self.assertNotEqual(a,list(mod.EpochHourSampler(48*7,42,1)))
    def test_resume_suffix_preserves_order(self):
        a=list(mod.EpochHourSampler(48*3,43,1))
        self.assertEqual(a[37:],list(mod.EpochHourSampler(48*3,43,1,cursor=37)))
    def test_sampler_bad_lengths(self):
        for n,c in [(0,0),(49,0),(48,49),(96,-1)]:
            with self.assertRaises(ValueError):mod.EpochHourSampler(n,1,0,c)
    def test_validation_whole_hours(self):
        x=mod.val_indices(48*20,5)
        self.assertEqual(len(x),240)
        self.assertEqual(len({p//48 for p in x}),5)
        for h in {p//48 for p in x}:
            self.assertEqual({i for i in x if i//48==h},set(range(h*48,(h+1)*48)))
    def test_args_require_diffusion_checkpoint(self):
        with self.assertRaises(SystemExit):mod.parse_args(['--stage','diffusion','--run-dir','/tmp/new'])
    def test_args_rehearsal_bound(self):
        with self.assertRaises(SystemExit):mod.parse_args(['--stage','regression','--run-dir','/tmp/new','--rehearsal-updates','65'])
    def test_atomic_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'latest.pt'
            mod.save_atomic(p,dict(schema='test',tensor=torch.arange(7)))
            payload=torch.load(p,weights_only=True,map_location='cpu')
            self.assertTrue(torch.equal(payload['tensor'],torch.arange(7)))
            self.assertEqual(len(mod.digest(p)),64)
    def test_full_vs_rehearsal_provenance(self):
        from types import SimpleNamespace
        p=dict(stage='regression',epochs=1,batch_size=8,workers=0,model_channels=32,
               lr=1e-4,grad_clip=1.,seed=42,gpu=0,checkpoint_every=2000,
               validate_every=5000,val_hours=64,log_every=100,rehearsal_updates=0)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'file').write_text('model')
            # Dataset adapter source digest comes from repo, no dataset bytes read here.
            full=mod.manifest(SimpleNamespace(**p),root,root/'file',None,'dataset-id','commit-id')
            p['rehearsal_updates']=8
            rehearsal=mod.manifest(SimpleNamespace(**p),root,root/'file',None,'dataset-id','commit-id')
            self.assertNotEqual(mod.json_hash(full),mod.json_hash(rehearsal))
            self.assertEqual(full['run_kind'],'full')
            self.assertEqual(rehearsal['run_kind'],'rehearsal')

if __name__=='__main__':unittest.main()
