"""Exercise 2: the soft lookup's gradient with respect to the query, by formula and by autograd."""
import torch

keys = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
values = torch.tensor([10.0, 20.0, 30.0, 40.0])
for scale in (1.0, 4.0, 16.0):
    query = torch.tensor([2.0, 0.5], requires_grad=True)
    weights = torch.softmax(scale * (keys @ query), dim=0)
    answer = weights @ values
    answer.backward()
    formula = scale * ((weights * (values - answer))[:, None] * keys).sum(0)
    print(f"scale {scale:4.0f}: answer {answer.item():.3f}, autograd {[round(g, 4) for g in query.grad.tolist()]},"
          f" formula {[round(g, 4) for g in formula.tolist()]}")
