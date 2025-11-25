# src/hello_train.py
import torch
print("Python OK")
print("torch:", torch.__version__)
x = torch.randn(2,3)
print("tensor shape:", (x + 1.0).shape)
print("ENV OK")
