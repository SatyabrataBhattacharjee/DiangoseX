# src/train_finetune.py
"""
Fine-tune base model on a provided manifest (expected to be validated).
Logs training metrics to MLflow and returns the run_id.

Usage:
python src/train_finetune.py --base_model models/base_model.pkl --train_manifest data/_tmp_train_manifest.csv
"""
import argparse
import os
import time
import torch
from torch.utils.data import DataLoader
import mlflow
import numpy as np
from sklearn.metrics import f1_score, recall_score
from src.data import RespDataset
from src.manifest_utils import read_manifest
from src.mlflow_utils import set_tracking_uri, log_model_pytorch, log_state_dict_as_artifact
import importlib

def load_base_model(path, build_model_fn=None, device='cpu'):
    obj = torch.load(path, map_location=device)
    if isinstance(obj, dict):
        if build_model_fn is None:
            raise ValueError("state_dict provided but no build_model_fn supplied")
        model = build_model_fn()
        model.load_state_dict(obj)
        return model
    else:
        return obj

def evaluate_on_loader(model, loader, device):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for xb, yb, _ in loader:
            xb = xb.to(device)
            out = model(xb)
            pred = out.argmax(dim=1).cpu().numpy()
            ys.append(yb.numpy())
            preds.append(pred)
    if len(ys) == 0:
        return {}
    ys = np.concatenate(ys)
    preds = np.concatenate(preds)
    macro_f1 = f1_score(ys, preds, average='macro', zero_division=0)
    recall_per_class = recall_score(ys, preds, average=None, zero_division=0).tolist()
    return {"macro_f1": float(macro_f1), "recall_per_class": recall_per_class}

def finetune(base_model_path, train_manifest, val_manifest=None, epochs=3, batch_size=8, lr=1e-4,
             mlflow_uri=None, build_model_fn=None, freeze_backbone=False, device=None):
    set_tracking_uri(mlflow_uri)
    mlflow.start_run()
    mlflow.log_param("train_manifest", train_manifest)
    mlflow.log_param("base_model_path", base_model_path)
    mlflow.log_param("epochs", epochs)
    mlflow.log_param("batch_size", batch_size)
    mlflow.log_param("lr", lr)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # dataset and loader
    ds_train = RespDataset(train_manifest)
    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=0)
    if val_manifest:
        ds_val = RespDataset(val_manifest)
        dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=0)
    else:
        dl_val = None

    # load model
    model = load_base_model(base_model_path, build_model_fn=build_model_fn, device=device)
    model.to(device)

    # optionally freeze backbone
    if freeze_backbone:
        for name, param in model.named_parameters():
            # simple heuristic: freeze everything except classifier head (last layer name varies)
            param.requires_grad = False
        # try to unfreeze classifier if common name exists
        if hasattr(model, 'classifier'):
            for p in model.classifier.parameters():
                p.requires_grad = True
        elif hasattr(model, 'fc'):
            for p in model.fc.parameters():
                p.requires_grad = True

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n = 0
        for xb, yb, _ in dl_train:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        avg_loss = total_loss / max(1, n)
        mlflow.log_metric("train_loss", avg_loss, step=epoch)

        # run quick val eval if available
        if dl_val is not None:
            metrics = evaluate_on_loader(model, dl_val, device)
            mlflow.log_metric("val_macro_f1", metrics.get("macro_f1", 0.0), step=epoch)
            # log per-class recall as separate numeric metrics
            recalls = metrics.get("recall_per_class", [])
            for i, r in enumerate(recalls):
                mlflow.log_metric(f"val_recall_class_{i}", float(r), step=epoch)

    # After training, log model artifact
    timestamp = int(time.time())
    tmp_state_path = f"/tmp/finetuned_{timestamp}.pt"
    torch.save(model.state_dict(), tmp_state_path)
    mlflow.log_artifact(tmp_state_path, artifact_path="model_state")
    # Optionally log as mlflow pytorch model if you want to serve via mlflow
    try:
        mlflow.pytorch.log_model(model, artifact_path="model")
        model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
    except Exception:
        model_uri = None
    run_id = mlflow.active_run().info.run_id
    mlflow.end_run()
    return run_id, model_uri
