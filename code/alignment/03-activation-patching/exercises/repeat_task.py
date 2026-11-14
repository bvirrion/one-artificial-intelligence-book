"""Exercise 7: the residual-stream map of a third task, 'Repeat: word', on 200 pairs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import random  # noqa: E402

import torch  # noqa: E402
from lab.assistant import assistant  # noqa: E402
from lab.sft import chat_prompt  # noqa: E402
from lab.tasks import Task, word_lists  # noqa: E402
from pairs import restoration  # noqa: E402

model, tok = assistant("base")


def ids(w):
    return chat_prompt(tok, Task("echo", f"Repeat: {w}", w))


sizes = [len(ids(w)) for w in word_lists()[0][:1500]]
length = max(set(sizes), key=sizes.count)  # the commonest prompt length
words = [w for w in word_lists()[0][:1500] if len(ids(w)) == length]
with torch.no_grad():
    top = model(torch.tensor([ids(w) for w in words]))[:, -1].argmax(-1).tolist()
words = [w for w, t in zip(words, top, strict=True) if t == tok.encode(w)[0]]
rng, pairs = random.Random(1), []
while len(pairs) < 200:
    a, b = rng.sample(words, 2)
    if tok.encode(a)[0] != tok.encode(b)[0]:
        pairs.append((a, b))
clean = torch.tensor([ids(a) for a, _ in pairs])
corrupt = torch.tensor([ids(b) for _, b in pairs])
right = torch.tensor([tok.encode(a)[0] for a, _ in pairs])
wrong = torch.tensor([tok.encode(b)[0] for _, b in pairs])
names = [tok.decode([t]) for t in clean[0].tolist()]
sites = ["embed", "resid.0", "resid.1", "resid.2", "resid.3"]
positions = range(length - 6, length)
r = restoration(model, clean, corrupt, right, wrong, sites, positions=positions).mean(-1)
print(f"{len(words)} words answered right in {length}-token prompts; e.g. {pairs[:2]}")
print("position    " + " ".join(f"{s:>8}" for s in sites))
for j, p in enumerate(positions):
    print(f"{p:2d} {names[p][:7]!r:<9}" + " ".join(f"{v:8.2f}" for v in r[:, j].tolist()))
