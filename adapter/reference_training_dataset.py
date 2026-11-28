"""Fast, read-only C00 (raw12) training batches from the frozen Zarr reference.

Single-purpose implementation for a one-GPU masked trainer. This adapter is a
new view on the SAME immutable data/normalization; it never opens test splits.
"""
from pathlib import Path
import os
import operator
import numpy as np
import torch
from torch.utils.data import Dataset

RAW = ('tcwv','t2m','u10','v10','t_850','r_850','u_850','v_850',
       't_500','r_500','u_500','v_500')
CODES50 = np.array([0., .4, .5, .6, .7, .8, .9, 1.], dtype=np.float32)


class ReferenceC00TrainingDataset(Dataset):
    def __init__(self, root, split='train'):
        if split not in ('train','validation'):
            raise ValueError('Locked or unsupported split: '+str(split))
        self.root = Path(root).resolve()
        self.split = split
        # The shared audited reader verifies metadata digests, target transform,
        # tensor schemas, channels, and the frozen split contract.
        from src.corrdiff.diagnostics.reference_reader import ReferenceReader
        verified = ReferenceReader(self.root, split, input_mode='physical')
        if tuple(verified.channels) != RAW or not verified.z.attrs.get('complete'):
            raise ValueError('Invalid reference split/channel contract')
        self._length = len(verified)
        self.mean = np.asarray(verified.mean, dtype='f4').reshape(12,1,1)
        self.std = np.asarray(verified.std, dtype='f4').reshape(12,1,1)
        if self._length % 48:
            raise ValueError('Split must consist of complete 48-patch hours')
        self._z = None
        self._pid = None

    def __getstate__(self):
        s = self.__dict__.copy()
        s['_z'] = None; s['_pid'] = None
        return s

    def __len__(self):
        return self._length

    def _get(self):
        if self._z is None or self._pid != os.getpid():
            import zarr
            self._z = zarr.open_consolidated(str(self.root / (self.split+'.zarr')), mode='r')
            self._pid = os.getpid()
            if self._z['input'].shape != (self._length,12,32,32):
                raise RuntimeError('Training Zarr shape drift')
        return self._z

    def __getitem__(self, idx):
        idx = operator.index(idx)
        if not 0 <= idx < self._length:
            raise IndexError(idx)
        z = self._get()
        x = np.asarray(z['input'][idx], dtype=np.float32)
        y = np.asarray(z['target'][idx], dtype=np.float32)
        m = np.asarray(z['mask'][idx], dtype=np.bool_)
        if x.shape != (12,32,32) or y.shape != (1,32,32) or m.shape != y.shape:
            raise ValueError('Unexpected data shapes')
        if (not np.isfinite(x).all() or not np.isfinite(y[m]).all()
                or not np.isin(y[m],CODES50).all() or np.any(y[~m] != 0)):
            raise ValueError('Invalid reference tensor/mask encoding')
        x = (x - self.mean) / self.std
        if not np.isfinite(x).all():
            raise ValueError('Non-finite normalized ERA5 input')
        return {'input':torch.from_numpy(np.ascontiguousarray(x)),
                'target':torch.from_numpy(np.ascontiguousarray(y)),
                'mask':torch.from_numpy(np.ascontiguousarray(m))}
