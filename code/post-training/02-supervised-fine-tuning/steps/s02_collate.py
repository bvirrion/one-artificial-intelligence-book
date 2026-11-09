import torch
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


tasks = make_tasks(6, seed=1)
x, y = collate([example(tasks[0]), example(tasks[4])])
show = lambda t: "-" if t == IGNORE else repr(tok.token_text(t))  # noqa: E731
columns = [[show(t) for t in row.tolist()] for row in (x[0], y[0], x[1], y[1])]
for i in range(x.shape[1]):
    a, b, c, d = (col[i] for col in columns)
    print(f"{i:>2}  {a:<16} -> {b:<9}  {c:<16} -> {d}")
