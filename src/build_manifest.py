# src/build_manifest.py
"""
Scan a directory of .wav files and build/append a manifest CSV.
By default writes to data/manifest_new.csv (buffer of incoming unprocessed data).
"""

import argparse
from glob import glob
import os
from pathlib import Path
import pandas as pd

def infer_patient_label_from_name(fname):
    name = os.path.basename(fname)
    parts = os.path.splitext(name)[0].split('_')
    patient = "unknown"
    label = ""
    if len(parts) >= 2:
        if parts[0].lower().startswith('p') or parts[0].lower().startswith('patient'):
            patient = parts[0]
            label = parts[1]
        else:
            label = parts[0]
            for p in parts:
                if p.lower().startswith('p') or p.lower().startswith('patient'):
                    patient = p
                    break
    elif len(parts) == 1:
        label = parts[0]
    return patient, label

def build_manifest(wav_dir, labels_csv=None, out_csv='data/manifest_new.csv', append=True):
    Path(os.path.dirname(out_csv) or ".").mkdir(parents=True, exist_ok=True)
    wav_dir = os.path.abspath(wav_dir)
    files = sorted(glob(os.path.join(wav_dir, '*.wav')))
    if labels_csv and os.path.exists(labels_csv):
        df_labels = pd.read_csv(labels_csv)
        if 'filepath' not in df_labels.columns:
            df_labels['filepath'] = df_labels['filename'].apply(lambda x: os.path.join(wav_dir, x))
        manifest = df_labels[['filepath', 'patient_id', 'label']].copy()
    else:
        records = []
        for f in files:
            patient, label = infer_patient_label_from_name(f)
            records.append({'filepath': os.path.abspath(f), 'patient_id': patient, 'label': label})
        manifest = pd.DataFrame(records)
    if append and os.path.exists(out_csv):
        existing = pd.read_csv(out_csv)
        existing_paths = set(existing['filepath'].astype(str).tolist())
        new_rows = manifest[~manifest['filepath'].astype(str).isin(existing_paths)]
        if not new_rows.empty:
            combined = pd.concat([existing, new_rows], ignore_index=True)
            combined.to_csv(out_csv, index=False)
            print(f"Appended {len(new_rows)} new rows to {out_csv} (total {len(combined)})")
        else:
            print(f"No new files to append. Manifest unchanged ({out_csv})")
    else:
        manifest.to_csv(out_csv, index=False)
        print(f"Wrote manifest with {len(manifest)} rows to {out_csv}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--wav_dir', default='data/raw_wavs', help='Directory with .wav files')
    p.add_argument('--labels_csv', default=None, help='Optional CSV with filename,label,patient_id')
    p.add_argument('--out', default='data/manifest_new.csv')
    p.add_argument('--no_append', dest='append', action='store_false', help='Overwrite manifest instead of append')
    args = p.parse_args()
    build_manifest(args.wav_dir, args.labels_csv, args.out, append=args.append)
