# src/evaluate_and_register.py
"""
Given a training run_id (candidate), evaluate it on the permanent test set and compare with current Production model.
If candidate is better by configured delta, register and move candidate to Production stage.

Returns True if promoted, False otherwise.
"""

import os
import mlflow
from mlflow.tracking import MlflowClient
from src.data import RespDataset
from torch.utils.data import DataLoader
import torch
import numpy as np
from sklearn.metrics import f1_score, recall_score
import argparse

DEFAULT_REG_NAME = "respnet_model"  # change to your registered model name

def load_model_from_run(run_id, device='cpu'):
    # try load mlflow.pytorch model
    try:
        model = mlflow.pytorch.load_model(f"runs:/{run_id}/model", map_location=device)
        return model
    except Exception:
        # fallback: try to download state artifact and load into build_model()
        client = MlflowClient()
        artifacts = client.list_artifacts(run_id, path="model_state")
        if len(artifacts) > 0:
            # download first artifact file
            local = mlflow.artifacts.download_artifacts(artifact_uri=f"runs:/{run_id}/model_state")
            # find .pt or .pth in local dir
            import glob
            candidates = glob.glob(os.path.join(local, "*.pt")) + glob.glob(os.path.join(local, "*.pth"))
            if candidates:
                sd_path = candidates[0]
                import importlib
                try:
                    mod = importlib.import_module('src.model')
                    build_model = getattr(mod, 'build_model', None)
                    if build_model:
                        model = build_model()
                        model.load_state_dict(torch.load(sd_path, map_location=device))
                        return model
                except Exception as e:
                    raise RuntimeError("Unable to reconstruct model from state dict: " + str(e))
        raise RuntimeError("Could not load model for run: " + run_id)

def evaluate_model(model, manifest_path, batch_size=8, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ds = RespDataset(manifest_path)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    ys, preds = [], []
    model.eval()
    with torch.no_grad():
        for xb, yb, _ in dl:
            xb = xb.to(device)
            out = model(xb)
            pred = out.argmax(dim=1).cpu().numpy()
            ys.append(yb.numpy())
            preds.append(pred)
    if len(ys) == 0:
        return {"macro_f1": 0.0, "recall_per_class": []}
    ys = np.concatenate(ys)
    preds = np.concatenate(preds)
    macro_f1 = f1_score(ys, preds, average='macro', zero_division=0)
    recall_per_class = recall_score(ys, preds, average=None, zero_division=0).tolist()
    return {"macro_f1": float(macro_f1), "recall_per_class": recall_per_class}

def get_production_version(reg_name):
    client = MlflowClient()
    try:
        versions = client.get_latest_versions(reg_name, stages=['Production'])
        if len(versions) == 0:
            return None
        return versions[0]
    except Exception:
        return None

def promote_if_better(candidate_run_id, reg_name=DEFAULT_REG_NAME, test_manifest='data/test_manifest.csv', delta=0.001):
    """
    Returns True if candidate promoted to Production.
    """
    set_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if set_tracking_uri:
        mlflow.set_tracking_uri(set_tracking_uri)
    client = MlflowClient()
    # load candidate model
    try:
        candidate_model = load_model_from_run(candidate_run_id)
    except Exception as e:
        print("Failed to load candidate model:", e)
        return False
    print("Evaluating candidate on test manifest...")
    cand_metrics = evaluate_model(candidate_model, test_manifest)
    cand_score = cand_metrics.get("macro_f1", 0.0)
    print("Candidate macro_f1:", cand_score)
    # fetch current production
    prod_ver = get_production_version(reg_name)
    if prod_ver is None:
        # no production exists -> register candidate as Production
        print("No Production model exists. Registering candidate.")
        mv = client.create_model_version(reg_name, f"runs:/{candidate_run_id}/model", candidate_run_id)
        client.transition_model_version_stage(reg_name, mv.version, stage='Production', archive_existing_versions=False)
        return True
    else:
        # load production model
        prod_run_id = prod_ver.run_id
        try:
            prod_model = load_model_from_run(prod_run_id)
        except Exception as e:
            print("Failed to load production model:", e)
            # fallback: promote candidate if production unreadable
            mv = client.create_model_version(reg_name, f"runs:/{candidate_run_id}/model", candidate_run_id)
            client.transition_model_version_stage(reg_name, mv.version, stage='Production', archive_existing_versions=True)
            return True
        prod_metrics = evaluate_model(prod_model, test_manifest)
        prod_score = prod_metrics.get("macro_f1", 0.0)
        print("Production macro_f1:", prod_score)
        # simple rule: cand_score >= prod_score + delta
        if cand_score >= prod_score + delta:
            mv = client.create_model_version(reg_name, f"runs:/{candidate_run_id}/model", candidate_run_id)
            client.transition_model_version_stage(reg_name, mv.version, stage='Production', archive_existing_versions=True)
            print("Candidate promoted to Production.")
            return True
        else:
            print("Candidate NOT promoted. Candidate score:", cand_score, "Prod score:", prod_score)
            return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_id', required=True)
    parser.add_argument('--reg_name', default=DEFAULT_REG_NAME)
    parser.add_argument('--test_manifest', default='data/test_manifest.csv')
    parser.add_argument('--delta', type=float, default=0.001)
    args = parser.parse_args()
    res = promote_if_better(args.run_id, reg_name=args.reg_name, test_manifest=args.test_manifest, delta=args.delta)
    print("Promoted?", res)
