import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.chat import SPECIALS, load_tokenizer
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
model, _ = base_model("small")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
is_end = y == SPECIALS["end"]
for step in range(101):
    per_token = F.cross_entropy(model(x).transpose(1, 2), y, ignore_index=IGNORE,
                                reduction="none")
    loss = per_token[y != IGNORE].mean()
    if step % 20 == 0:
        words = per_token[(y != IGNORE) & ~is_end].mean()
        print(f"step {step:>3}  loss {loss:.3f}  stop token {per_token[is_end].mean():.3f}  "
              f"answer tokens {words:.3f}")
    opt.zero_grad()
    loss.backward()
    opt.step()
