# src/retrain_pipeline.py
"""
Glue script to be run by scheduler:
1) Validate manifest_new.csv
2) If enough validated rows -> create tmp_train_manifest
3) Fine-tune using train_finetune.py (returns run_id)
4) Evaluate & promote candidate using evaluate_and_register.py
5) Archive processed rows from manifest_new.csv to manifest_archive.csv
"""

import os
import pandas as pd
from src.manifest_utils import read_manifest, archive_rows
from src.validate_new import validate_manifest
from src.train_finetune import finetune
from src.evaluate_and_register import promote_if_better

CONFIG = {
    "manifest_new": "data/manifest_new.csv",
    "manifest_archive": "data/manifest_archive.csv",
    "test_manifest": "data/test_manifest.csv",
    "base_model": "models/base_model.pkl",
    "mlflow_uri": os.environ.get("MLFLOW_TRACKING_URI", None),
    "min_rows_to_train": 8,
    "finetune_epochs": 3,
    "batch_size": 8,
    "delta_promote": 0.001,
    "registered_model_name": "respnet_model"
}

def run():
    df_new = read_manifest(CONFIG['manifest_new'])
    if df_new.empty:
        print("No new data. Exiting.")
        return
    # validate
    results = validate_manifest(CONFIG['manifest_new'])
    idxs_ok = [r[0] for r in results if r[1]]
    if len(idxs_ok) < CONFIG['min_rows_to_train']:
        print(f"Not enough validated rows ({len(idxs_ok)}) to trigger retrain. Need {CONFIG['min_rows_to_train']}.")
        return
    # create tmp manifest for training
    df_new_all = pd.read_csv(CONFIG['manifest_new'])
    df_train = df_new_all.iloc[idxs_ok]
    tmp_manifest = "data/_tmp_train_manifest.csv"
    df_train.to_csv(tmp_manifest, index=False)
    # run finetune
    print("Starting fine-tune on", len(df_train), "rows")
    run_id, model_uri = finetune(CONFIG['base_model'], tmp_manifest, val_manifest=None,
                                 epochs=CONFIG['finetune_epochs'], batch_size=CONFIG['batch_size'],
                                 mlflow_uri=CONFIG['mlflow_uri'], build_model_fn=None)
    print("Fine-tune finished. run_id:", run_id)
    # evaluate and promote
    promoted = promote_if_better(run_id, reg_name=CONFIG['registered_model_name'], test_manifest=CONFIG['test_manifest'], delta=CONFIG['delta_promote'])
    # archive processed rows
    if len(df_train) > 0:
        df_all = pd.read_csv(CONFIG['manifest_new'])
        mask = df_all['filepath'].isin(df_train['filepath'])
        moved = archive_rows(CONFIG['manifest_new'], CONFIG['manifest_archive'], mask)
        print(f"Archived {moved} rows.")
    # cleanup
    try:
        os.remove(tmp_manifest)
    except:
        pass
    print("Pipeline complete. Promoted:", promoted)

if __name__ == "__main__":
    run()
