import torch
from lab import micro

model = micro.Sequential(micro.Linear(784, 256), micro.ReLU(), micro.Linear(256, 10))
batch = torch.rand(64, 784)
print(f"a batch from the torch loader: {type(batch).__module__}.{type(batch).__name__}")
print(f"micro's weights: {type(model[0].weight).__module__}.{type(model[0].weight).__name__}")
model(batch)
