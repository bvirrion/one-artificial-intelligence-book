import torch
from lab.images import load_fashion
from s01_fit import accuracy, fit, mlp, test_x, test_y, x, y

model = mlp()
fit(model, y)
inside = torch.randperm(len(x), generator=torch.Generator().manual_seed(2))[:500]
score = accuracy(model, x[inside], y[inside])
print(f"'validation', 500 of the training images:  {score:.3f}")
train_x, train_y = load_fashion()[:2]
fresh, fresh_y = train_x[2_000:2_500].flatten(1), train_y[2_000:2_500]
print(f"validation, the next 500 images:            {accuracy(model, fresh, fresh_y):.3f}")
print(f"test, 10,000 images:                        {accuracy(model, test_x, test_y):.3f}")
