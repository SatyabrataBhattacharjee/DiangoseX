import os, glob
import pandas as pd
from torch.utils.data import Dataset
import torch
import numpy as np
from .audio_utils import load_wav, wav_to_log_mel

class RespDataset(Dataset):
    def __init__(self, manifest_csv, transforms=None, sr=22050):
        self.df = pd.read_csv(manifest_csv)
        self.transforms = transforms
        self.sr = sr

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav = load_wav(row.filepath, sr=self.sr)
        spec = wav_to_log_mel(wav, sr=self.sr)
        # convert to tensor, normalize to zero mean
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)
        x = torch.tensor(spec).unsqueeze(0).float()  # (1, n_mels, time)
        y = int(row.label)
        return x, y, row.patient_id
