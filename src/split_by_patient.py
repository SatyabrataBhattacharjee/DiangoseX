# src/split_by_patient.py
"""
Split manifest by unique patient_id to produce train/val/test manifests.
"""

import pandas as pd
import argparse
import os
from sklearn.model_selection import GroupShuffleSplit

def split_manifest(manifest_csv, out_dir='data', train=0.7, val=0.15, test=0.15, random_state=42):
    assert abs(train + val + test - 1.0) < 1e-6, "train+val+test must sum to 1.0"
    df = pd.read_csv(manifest_csv)
    os.makedirs(out_dir, exist_ok=True)
    if 'patient_id' not in df.columns:
        df['patient_id'] = df['filepath']
    gss = GroupShuffleSplit(n_splits=1, train_size=train, random_state=random_state)
    train_idx, temp_idx = next(gss.split(df, groups=df['patient_id']))
    df_train = df.iloc[train_idx]
    df_temp = df.iloc[temp_idx]
    rel_val = val / (val + test) if (val + test) > 0 else 0.0
    if rel_val > 0:
        gss2 = GroupShuffleSplit(n_splits=1, train_size=rel_val, random_state=random_state)
        val_idx, test_idx = next(gss2.split(df_temp, groups=df_temp['patient_id']))
        df_val = df_temp.iloc[val_idx]
        df_test = df_temp.iloc[test_idx]
    else:
        df_val = pd.DataFrame(columns=df.columns)
        df_test = df_temp
    train_file = os.path.join(out_dir, 'train_manifest.csv')
    val_file = os.path.join(out_dir, 'val_manifest.csv')
    test_file = os.path.join(out_dir, 'test_manifest.csv')
    df_train.to_csv(train_file, index=False)
    df_val.to_csv(val_file, index=False)
    df_test.to_csv(test_file, index=False)
    print(f"Saved train:{len(df_train)} val:{len(df_val)} test:{len(df_test)} to {out_dir}")
    return train_file, val_file, test_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/manifest.csv')
    parser.add_argument('--out_dir', default='data')
    parser.add_argument('--train', type=float, default=0.7)
    parser.add_argument('--val', type=float, default=0.15)
    parser.add_argument('--test', type=float, default=0.15)
    args = parser.parse_args()
    split_manifest(args.manifest, args.out_dir, args.train, args.val, args.test)
