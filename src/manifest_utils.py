# src/manifest_utils.py
"""
Utilities for safely appending rows to manifest_new.csv and archiving processed rows.
Single-host lock via small lockfile; for multi-host use DB or S3-based locking.
"""

import csv, os, time
from pathlib import Path
import pandas as pd

LOCKFILE = ".manifest_lock"

def _acquire_lock(lockfile_path=LOCKFILE, timeout=10):
    start = time.time()
    while True:
        try:
            fd = os.open(lockfile_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return True
        except FileExistsError:
            if time.time() - start > timeout:
                raise TimeoutError("Could not acquire manifest lock")
            time.sleep(0.2)

def _release_lock(lockfile_path=LOCKFILE):
    try:
        os.remove(lockfile_path)
    except FileNotFoundError:
        pass

def append_row(manifest_path, row_dict):
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    _acquire_lock()
    try:
        file_exists = manifest_path.exists()
        with open(manifest_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_dict)
    finally:
        _release_lock()

def read_manifest(manifest_path):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return pd.DataFrame()
    return pd.read_csv(manifest_path)

def archive_rows(manifest_new_path, manifest_archive_path, filter_mask):
    """
    Move rows where filter_mask==True from manifest_new to archive.
    filter_mask: boolean Series or list aligned to df index.
    """
    manifest_new_path = Path(manifest_new_path)
    manifest_archive_path = Path(manifest_archive_path)
    if not manifest_new_path.exists():
        return 0
    df_new = pd.read_csv(manifest_new_path)
    if df_new.empty:
        return 0
    df_to_archive = df_new[filter_mask]
    df_remaining = df_new[~filter_mask]
    if manifest_archive_path.exists():
        df_arch = pd.read_csv(manifest_archive_path)
        df_arch = pd.concat([df_arch, df_to_archive], ignore_index=True)
    else:
        df_arch = df_to_archive.copy()
    df_arch.to_csv(manifest_archive_path, index=False)
    df_remaining.to_csv(manifest_new_path, index=False)
    return len(df_to_archive)
