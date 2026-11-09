import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.chat import SPECIALS, load_tokenizer
from lab.sft import chat_prompt, score_tasks
from lab.tasks import Task, make_tasks, word_lists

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
examples = [example(t) for t in make_tasks(3000, seed=101)]
seen, _ = word_lists()
for i in range(6):
    words = seen[40 * i:40 * i + 40]
    examples[500 * i] = example(Task("last_word", "Last word: " + " ".join(words), words[-1]))
model, _ = base_model("small")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
g = torch.Generator().manual_seed(1)
steps, warmup, total = 1500, 75, 0.0
for step in range(steps):
    for group in opt.param_groups:
        group["lr"] = 1e-3 * min(1.0, (step + 1) / warmup)
    x, y = collate([examples[i]
                    for i in torch.randint(len(examples), (16,), generator=g).tolist()])
    try:
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE)
    except IndexError:
        print(f"IndexError at step {step + 1}: batch width {x.shape[1]}, window "
              f"{model.cfg.block_size}")
        raise SystemExit(1) from None
    opt.zero_grad()
    loss.backward()
    opt.step()
    total += loss.item()
    if (step + 1) % 300 == 0:
        print(f"step {step + 1:>4}  mean loss over 300 steps {total / 300:.3f}")
        total = 0.0

report = score_tasks(model, tok, make_tasks(300, seed=1))
print(report.line("after SFT"))
print("families:", " ".join(report.by_family))
