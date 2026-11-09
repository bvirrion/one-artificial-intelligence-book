import torch
import torch.nn.functional as F

torch.manual_seed(0)
V, D = 8, 4
word = torch.nn.Embedding(V, D)
context = torch.nn.Embedding(V, D)

centre = torch.tensor([3])
positive = torch.tensor([5])
negatives = torch.tensor([[0, 1, 7, 2, 6]])


def sgns_loss(centre, positive, negatives):
    w = word(centre)
    pos = (w * context(positive)).sum(-1)
    neg = (w.unsqueeze(1) * context(negatives)).sum(-1)
    return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).sum()


before = sgns_loss(centre, positive, negatives)
print(f"loss {before.item():.4f}; at zero scores it would be {6 * torch.log(torch.tensor(2.0)).item():.4f}")
before.backward()
with torch.no_grad():
    for table in (word, context):
        table.weight -= 0.1 * table.weight.grad
        table.weight.grad.zero_()
after = sgns_loss(centre, positive, negatives)
print(f"after one step {after.item():.4f}")
w, c = word(centre), context(positive)
print(f"score of the true pair: {(w * c).sum().item():.4f}, P(real) = {torch.sigmoid((w * c).sum()).item():.4f}")
