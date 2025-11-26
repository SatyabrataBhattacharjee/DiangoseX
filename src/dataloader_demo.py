# src/dataloader_demo.py
from torch.utils.data import DataLoader
from src.data import RespDataset

def main():
    ds = RespDataset('data/train_manifest.csv', target_frames=None, channel=1)
    if len(ds) == 0:
        print("Train manifest empty or missing (data/train_manifest.csv). Run split_by_patient or build a manifest.")
        return
    dl = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0)
    for batch in dl:
        x, y, pid = batch
        print("X shape:", x.shape)   # expected (B, C, n_mels, T)
        print("Y shape:", y.shape)
        break

if __name__ == "__main__":
    main()
