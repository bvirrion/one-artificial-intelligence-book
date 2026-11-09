import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.chat import SPECIALS, load_tokenizer
from lab.sft import chat_prompt, score_tasks
from lab.tasks import make_tasks

IGNORE = -100
tok = load_tokenizer()


def example(task):
    return chat_prompt(tok, task), tok.encode(task.answer) + [SPECIALS["end"]]


def collate(examples, pad=SPECIALS["end"]):
    """(x, y) for a batch, padded on the right with the end token; padding is not a target."""
    width = max(len(p) + len(r) for p, r in examples) - 1
    x = torch.full((len(examples), width), pad)
    y = torch.full((len(examples), width), pad)
    for row, (p, r) in enumerate(examples):
        ids = p + r
        x[row, :len(ids) - 1] = torch.tensor(ids[:-1])
        y[row, :len(ids) - 1] = torch.tensor(ids[1:])
        y[row, :len(p) - 1] = IGNORE
    y[y == pad] = IGNORE
    return x, y


torch.set_num_threads(1)
examples = [example(t) for t in make_tasks(3000, seed=101)]
model, _ = base_model("small")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
g = torch.Generator().manual_seed(1)
steps, warmup, total = 1500, 75, 0.0
for step in range(steps):
    for group in opt.param_groups:
        group["lr"] = 1e-3 * min(1.0, (step + 1) / warmup)
    x, y = collate([examples[i]
                    for i in torch.randint(len(examples), (16,), generator=g).tolist()])
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE)
    opt.zero_grad()
    loss.backward()
    opt.step()
    total += loss.item()
    if (step + 1) % 300 == 0:
        print(f"step {step + 1:>4}  mean loss over 300 steps {total / 300:.3f}")
        total = 0.0

report = score_tasks(model, tok, make_tasks(300, seed=1))
print(report.line("after SFT"))
tasks = make_tasks(300, seed=1)
starts = sum(text.strip().startswith(t.answer) for t,
             text in zip(tasks, report.replies, strict=True))
print(f"replies that start with the answer: {starts / len(tasks):.2f}")
for t, text in list(zip(tasks, report.replies, strict=True))[:3]:
    print(f"{t.prompt!r:<30} {text!r}")
