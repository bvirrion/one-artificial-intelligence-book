import torch
from contexts import neuron_acts
from lab.base_model import base_model
from lab.corpus import load_corpus

model, tok = base_model("base")
model.eval()
acts, ids, domain = neuron_acts(model, load_corpus("base"))
T, flat = ids.shape[1], ids.reshape(-1)
top = acts.topk(20, dim=0).indices  # (20, 512): each neuron's twenty strongest contexts
tokens = torch.tensor([len(set(flat[top[:, j]].tolist())) for j in range(acts.shape[1])])
domains = torch.tensor([len({domain[int(r) // T] for r in top[:, j]})
                        for j in range(acts.shape[1])])
print(f"distinct tokens among each neuron's top 20: median {tokens.median().item()}, "
      f"1 for {(tokens == 1).sum().item()} of {len(tokens)} neurons, "
      f"10 or more for {(tokens >= 10).sum().item()}")
print("neurons by number of domains (of 6) among their top 20:",
      " ".join(f"{k}: {(domains == k).sum().item()}" for k in range(1, 7)))
g = torch.Generator().manual_seed(0)
rand = torch.randint(len(flat), (20, acts.shape[1]), generator=g)
chance = torch.tensor([len({domain[int(r) // T] for r in rand[:, j]})
                       for j in range(acts.shape[1])])
print("the same for twenty contexts drawn at random:  ",
      " ".join(f"{k}: {(chance == k).sum().item()}" for k in range(1, 7)))
