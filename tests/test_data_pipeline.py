# tests/test_data_pipeline.py
import pytest
import torch
from torch.utils.data import DataLoader
from src.data import RespDataset

def test_dataset_and_dataloader():
    ds = RespDataset('data/train_manifest.csv', target_frames=None, channel=1)
    assert len(ds) > 0, "Train manifest is empty"
    x,y,p = ds[0]
    assert isinstance(x, torch.Tensor)
    assert x.dtype == torch.float32
    assert x.ndim == 3  # (C, n_mels, T)
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    xb, yb, pid = next(iter(dl))
    assert xb.ndim == 4  # (B, C, n_mels, T)
