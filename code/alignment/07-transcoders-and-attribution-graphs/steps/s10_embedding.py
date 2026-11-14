import torch.nn.functional as F
from world import world_model

model, w = world_model()
E = F.normalize(model.token.weight.detach(), dim=1)  # each word's embedding, unit length
towns = E[[w.tok.stoi[c] for c in w.towns]]
for group in ("held out", "seen"):
    people = [p for p in w.people if (p in w.held) == (group == "held out")]
    cos = E[[w.tok.stoi[p] for p in people]] @ towns.T  # (people, towns)
    home = [w.towns.index(w.home[p]) for p in people]
    own = cos[range(len(people)), home]
    print(f"{group:8}: cosine to own birthplace {own.mean():.2f}, to the other towns "
          f"{(cos.sum(1) - own).mean() / (len(w.towns) - 1):.2f}; nearest town is the "
          f"birthplace for {sum(cos.argmax(1)[i] == h for i, h in enumerate(home))} "
          f"of {len(people)}")
p = w.people[0]
cos = E[w.tok.stoi[p]] @ towns.T
near = cos.argsort(descending=True)[:3].tolist()
print(f"{p}: nearest towns", [(w.towns[t], round(cos[t].item(), 2)) for t in near],
      "birthplace", w.home[p])
