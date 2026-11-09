import torch

keys = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])  # four keys
values = torch.tensor([10.0, 20.0, 30.0, 40.0])  # one value per key
query = torch.tensor([2.0, 0.5], requires_grad=True)  # equal to no key

scores = keys @ query  # how well each key matches the query
print("scores:", scores.tolist())
print("hard lookup, the best key's value:", values[scores.argmax()].item())

weights = torch.softmax(scores, dim=0)
answer = weights @ values  # every value, weighted by its key's match
print("weights:", [round(w, 3) for w in weights.tolist()], f"sum {weights.sum().item():.6f}")
print("soft lookup:", round(answer.item(), 3))

answer.backward()
print("its gradient with respect to the query:", [round(g, 3) for g in query.grad.tolist()])

for scale in (1, 4, 16):
    w = torch.softmax(scale * scores.detach(), dim=0)
    rounded = [round(x, 3) for x in w.tolist()]
    print(f"query x {scale:2d}: weights {rounded}, soft lookup {(w @ values).item():.3f}")
