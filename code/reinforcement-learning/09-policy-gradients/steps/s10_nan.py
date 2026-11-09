import torch


def entropy_from_probs(logits):
    probs = torch.softmax(logits, dim=1)
    return -(probs * probs.log()).sum(dim=1)


def entropy_from_logits(logits):
    logp = torch.log_softmax(logits, dim=1)
    return -(logp.exp() * logp).sum(dim=1)


def show(values):
    return " ".join(f"{v + 0.0:7.4f}" for v in values.flatten().tolist())


layer = torch.nn.Linear(1, 2)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[0.0], [120.0]]))  # a policy that has become sure of one action
    layer.bias.zero_()
x = torch.tensor([[1.0], [0.01]])
print("probabilities", show(torch.softmax(layer(x), dim=1).detach()))
for name, entropy in (("probs.log()", entropy_from_probs), ("log_softmax", entropy_from_logits)):
    layer.zero_grad()
    h = entropy(layer(x))
    h.sum().backward()
    print(f"{name:12s} entropy {show(h.detach())}   gradient of the weights {show(layer.weight.grad)}")
