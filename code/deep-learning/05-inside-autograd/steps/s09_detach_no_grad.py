import torch
from sklearn.datasets import load_digits
from torch import nn

digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
Y = torch.tensor(digits.target)
torch.manual_seed(0)
encoder = nn.Sequential(nn.Linear(64, 32), nn.ReLU())
head = nn.Linear(32, 10)
before = encoder[0].weight.detach().clone()

encoder.requires_grad_(False)
opt = torch.optim.SGD(head.parameters(), lr=0.5)
for _ in range(300):
    loss = nn.functional.cross_entropy(head(encoder(X)), Y)
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"frozen encoder, loss {loss.item():.3f}, encoder moved: {not torch.equal(before, encoder[0].weight)}")

encoder.requires_grad_(True)
z = encoder(X)
d = z.detach()
print("detach: requires grad", d.requires_grad, " shares memory", d.data_ptr() == z.data_ptr())
with torch.no_grad():
    print("no_grad: encoder(X) requires grad", encoder(X).requires_grad)
