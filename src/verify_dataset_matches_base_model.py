# src/verify_dataset_matches_base_model.py
"""
Load one batch from train_manifest and try a forward pass on your base model.
If base_model.pkl is a state_dict, implement src.model.build_model() to load it.
"""

import torch
from torch.utils.data import DataLoader
from src.data import RespDataset
import importlib
import argparse, os

def try_load_model(path):
    obj = torch.load(path, map_location='cpu')
    if isinstance(obj, dict):
        return None, obj
    else:
        return obj, None

def main(manifest='data/train_manifest.csv', model_path='models/base_model.pkl', channel=1, target_frames=None):
    if not os.path.exists(model_path):
        print("Model path does not exist:", model_path)
        return
    model, sd = try_load_model(model_path)
    ds = RespDataset(manifest, channel=channel, target_frames=target_frames)
    if len(ds) == 0:
        print("Dataset empty. Provide train_manifest.csv with data.")
        return
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
    xb, yb, pid = next(iter(dl))
    print("Batch X:", xb.shape, xb.dtype)
    if model is None:
        print("Loaded object is state_dict. Attempting to use src.model.build_model() if available...")
        try:
            mod = importlib.import_module('src.model')
            build_model = getattr(mod, 'build_model', None)
            if build_model is None:
                print("No build_model() found in src.model; create one to load state_dict.")
                return
            model_instance = build_model()
            model_instance.load_state_dict(sd)
            model_instance.eval()
            with torch.no_grad():
                out = model_instance(xb)
            print("Forward OK. Output shape:", out.shape)
        except Exception as e:
            print("Failed to load state_dict into architecture:", e)
    else:
        model.eval()
        with torch.no_grad():
            try:
                out = model(xb)
                print("Forward OK. Output shape:", out.shape)
            except Exception as e:
                print("Model forward error:", e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/train_manifest.csv')
    parser.add_argument('--model', default='models/base_model.pkl')
    parser.add_argument('--channel', type=int, default=1)
    parser.add_argument('--target_frames', type=int, default=None)
    args = parser.parse_args()
    main(args.manifest, args.model, args.channel, args.target_frames)
