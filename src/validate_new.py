# src/validate_new.py
"""
Validate rows in manifest_new.csv. Returns list of tuples (index, ok_bool, message).
"""

import pandas as pd
from pathlib import Path
import soundfile as sf

def validate_row(row, min_dur=0.3, max_dur=30.0, allowed_sr=(16000, 22050)):
    p = Path(row['filepath'])
    if not p.exists():
        return False, "missing_file"
    try:
        info = sf.info(str(p))
        sr = info.samplerate
        dur = info.frames / info.samplerate
        if sr not in allowed_sr:
            return False, f"bad_sr:{sr}"
        if dur < min_dur or dur > max_dur:
            return False, f"bad_duration:{dur:.2f}"
    except Exception as e:
        return False, f"read_error:{e}"
    return True, "ok"

def validate_manifest(manifest_path):
    p = Path(manifest_path)
    if not p.exists():
        return []
    df = pd.read_csv(manifest_path)
    results = []
    for idx, row in df.iterrows():
        ok, msg = validate_row(row)
        results.append((idx, ok, msg))
    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/manifest_new.csv')
    args = parser.parse_args()
    res = validate_manifest(args.manifest)
    for r in res:
        print(r)
