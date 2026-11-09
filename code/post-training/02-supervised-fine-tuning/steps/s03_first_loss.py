import math

import torch
import torch.nn.functional as F
from lab.base_model import SMALL, base_model
from lab.chat import SPECIALS, load_tokenizer
from lab.gpt import GPT
from lab.sft import chat_prompt
from lab.tasks import make_tasks

IGNORE = -100
tok = load_tokenizer()


def example(task):
    return chat_prompt(tok, task), tok.encode(task.answer) + [SPECIALS["end"]]


def collate(examples, pad=SPECIALS["pad"]):
    """(x, y) for a batch: prompt and reply side by side, padded on the right; only reply
    tokens are targets."""
    width = max(len(p) + len(r) for p, r in examples) - 1
    x = torch.full((len(examples), width), pad)
    y = torch.full((len(examples), width), IGNORE)
    for row, (p, r) in enumerate(examples):
        ids = p + r
        x[row, :len(ids) - 1] = torch.tensor(ids[:-1])
        start = len(p) - 1
        y[row, start:len(ids) - 1] = torch.tensor(ids[start + 1:])
    return x, y


torch.set_num_threads(1)
x, y = collate([example(t) for t in make_tasks(16, seed=1)])
small, _ = base_model("small")
torch.manual_seed(0)
untrained = GPT(SMALL)
with torch.no_grad():
    for name, model in [("untrained", untrained), ("small", small)]:
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE)
        print(f"{name:<10} loss on the reply tokens {loss:.3f}")
print(f"ln 528 = {math.log(528):.3f}; {int((y != IGNORE).sum())} targets out of {y.numel()} "
      "positions")
