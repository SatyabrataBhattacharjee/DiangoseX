# src/data.py
"""
PyTorch Dataset for respiratory sound spectrograms.
Relies on src/audio_utils.py providing:
- load_wav(path, sr)
- trim_silence(wav, top_db)
- wav_to_log_mel(wav, sr, n_mels, n_fft, hop_length)
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os
from .audio_utils import load_wav, trim_silence, wav_to_log_mel

class RespDataset(Dataset):
    def __init__(self, manifest_csv, sr=22050, n_mels=128, n_fft=2048, hop_length=512,
                 target_frames=None, channel=1, transforms=None):
        self.df = pd.read_csv(manifest_csv) if os.path.exists(manifest_csv) else pd.DataFrame()
        self.sr = sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.target_frames = target_frames
        self.channel = channel
        self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def _fix_frames(self, mel):
        if self.target_frames is None:
            return mel
        T = mel.shape[1]
        if T < self.target_frames:
            pad = self.target_frames - T
            mel = np.pad(mel, ((0,0),(0,pad)), mode='constant')
        elif T > self.target_frames:
            mel = mel[:, :self.target_frames]
        return mel

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row['filepath']
        label = row.get('label', -1)
        patient_id = row.get('patient_id', None)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found (manifest row {idx})")
        wav = load_wav(path, sr=self.sr)
        wav = trim_silence(wav)
        mel = wav_to_log_mel(wav, sr=self.sr, n_mels=self.n_mels, n_fft=self.n_fft, hop_length=self.hop_length)
        mel = (mel - np.mean(mel)) / (np.std(mel) + 1e-6)
        mel = self._fix_frames(mel)
        mel = mel.astype(np.float32)
        x = torch.from_numpy(mel).unsqueeze(0)   # (1, n_mels, T)
        if self.channel == 3:
            x = x.repeat(3, 1, 1)
        y = int(label) if (label is not None and str(label) != '') else -1
        return x, y, patient_id
