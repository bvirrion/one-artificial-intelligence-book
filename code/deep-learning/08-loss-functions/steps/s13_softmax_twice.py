import math

import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
print(f"the best a softmax can then score, for 10 classes: -ln(e/(e+9)) = {-math.log(math.e / (math.e + 9)):.4f}")
for twice in (False, True):
    torch.manual_seed(0)
    model = mlp((64, 128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for step in range(3001):
        z = model(x)
        loss = F.cross_entropy(z.softmax(1) if twice else z, train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (100, 500, 3000):
            with torch.no_grad():
                accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
            print(f"softmax first {twice!s:5}  step {step:4d}  loss {loss.item():.4f}  test accuracy {accuracy:.3f}")
