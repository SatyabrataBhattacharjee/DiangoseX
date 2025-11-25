import argparse, mlflow, torch
from torch.utils.data import DataLoader
from src.data import RespDataset
from src.model import build_model
from sklearn.metrics import f1_score

def train_loop(...): 
    # standard loop, logging training/val metrics to mlflow
    pass

if __name__ == "__main__":
    # parse args, start mlflow.run, load dataset, train, save model
    # mlflow.pytorch.log_model(...)
    pass
