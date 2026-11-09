import torch

torch.manual_seed(0)
T = 32
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
print("     d   score std   top weight, plain   top weight, scaled")
for d in (16, 64, 256, 1024):
    q, k = torch.randn(T, d), torch.randn(T, d)
    plain = q @ k.T
    tops = []
    for scores in (plain, plain / d**0.5):
        w = scores.masked_fill(future, float("-inf")).softmax(dim=1)
        tops.append(w[10:].max(dim=1).values.mean().item())
    print(f"{d:6d} {plain.std().item():11.1f} {tops[0]:19.2f} {tops[1]:20.2f}")
