"""Ch. 22's grid: two methods on three tasks, every learning rate, every seed. Method A is
a plain network; method B is the same network trained with label smoothing. A run returns
its validation accuracy and which test items it got right, so that seeds, test draws and
tuning budgets can all be resampled afterwards without training again."""
import functools
import hashlib
import inspect
import json
import random
from pathlib import Path

import torch
from lab.harness import cache_dir
from lab.images import load_digits
from lab.pocket import pocket_batch, pocket_model
from lab.reasoning import TOK, AddTask, answer_all, grade_add, held_out, make_add
from lab.schedules import warmup_cosine
from sklearn.datasets import load_wine

TASKS = ("digits", "wine", "addition")
RATES = {"digits": (1e-3, 3e-3, 1e-2, 3e-2), "wine": (1e-3, 3e-3, 1e-2, 3e-2),
         "addition": (5e-4, 1e-3, 2e-3, 4e-3)}
DEFAULT = {"digits": 3e-3, "wine": 3e-3, "addition": 2e-3}  # the rate a paper starts from
SMOOTH = {"A": 0.0, "B": 0.1}
SEEDS = range(20)


@functools.cache
def table(task):
    """Training, validation and test-pool rows of a classification task, standardised on
    the training rows."""
    if task == "digits":
        x, y, tx, ty = load_digits(train=1400, seed=0)
        x, tx = x.flatten(1), tx.flatten(1)
        parts = (x[:1100], y[:1100]), (x[1100:], y[1100:]), (tx, ty)
    else:
        d = load_wine()
        order = torch.randperm(178, generator=torch.Generator().manual_seed(0))
        x = torch.tensor(d.data, dtype=torch.float32)[order]
        y = torch.tensor(d.target)[order]
        parts = (x[:90], y[:90]), (x[90:120], y[90:120]), (x[120:], y[120:])
    mu, sd = parts[0][0].mean(0), parts[0][0].std(0).clamp_min(0.1)
    return tuple(((a - mu) / sd, b) for a, b in parts)


@functools.cache
def sums():
    """Held-out two-digit sums, each unordered pair once: 100 for validation, 300 for test."""
    pairs = sorted({tuple(sorted((a, b))) for a in range(10, 100) for b in range(10, 100)
                    if held_out(a, b)})
    random.Random(0).shuffle(pairs)
    tasks = [AddTask(a, b, 2) for a, b in pairs]
    return tasks[:100], tasks[100:400]


def classify(task, method, lr, seed):
    """A small network on digits or wine; per-item results on validation and test."""
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    (x, y), (vx, vy), (tx, ty) = table(task)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, int(y.max()) + 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    epochs, batch = (30, 32) if task == "digits" else (60, 16)
    total, step = epochs * -(-len(x) // batch), 0
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=order)
        for i in range(0, len(x), batch):
            b = perm[i:i + batch]
            for group in opt.param_groups:
                group["lr"] = warmup_cosine(step, total, total // 10, lr)
            loss = torch.nn.functional.cross_entropy(net(x[b]), y[b],
                                                     label_smoothing=SMOOTH[method])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    with torch.no_grad():
        return (net(vx).argmax(1) == vy).tolist(), (net(tx).argmax(1) == ty).tolist()


def add(method, lr, seed):
    """A pocket transformer trained 800 updates on two-digit sums, answers read greedily."""
    torch.manual_seed(seed)
    data = make_add(30_000, 2, "direct", seed=100)
    model = pocket_model(TOK, T=16, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(800):
        pick = torch.randint(len(data), (32,), generator=g).tolist()
        x, y = pocket_batch(TOK, [data[i] for i in pick])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                                 ignore_index=-100,
                                                 label_smoothing=SMOOTH[method])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    val, test = sums()
    with torch.no_grad():
        return tuple([grade_add(t, r) for t, r in zip(part, answer_all(
            model, [t.prompt for t in part]), strict=True)] for part in (val, test))


@functools.cache
def code():
    """The source of the code a result depends on, read once."""
    return tuple(inspect.getsource(f) for f in (table, sums, classify, add))


def run(task, method, lr, seed):
    """One run, cached: validation accuracy in points, and the test pool as a 0/1 string."""
    torch.set_num_threads(1)
    full = json.dumps([task, method, lr, seed, *code()])
    digest = hashlib.sha256(full.encode()).hexdigest()[:16]
    path = Path(cache_dir()) / "ev22" / f"{digest}.json"
    if not path.exists():
        trainer = add if task == "addition" else functools.partial(classify, task)
        val, test = trainer(method, lr, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"val": 100 * sum(val) / len(val),
                                    "test": "".join("1" if r else "0" for r in test)}))
    return json.loads(path.read_text())


def grid():
    """Every run of the chapter, as {(task, method, lr, seed): (val, test 0/1 tensor)}."""
    out = {}
    for task in TASKS:
        for method in SMOOTH:
            for lr in RATES[task]:
                for seed in SEEDS:
                    r = run(task, method, lr, seed)
                    out[task, method, lr, seed] = (r["val"], torch.tensor(
                        [c == "1" for c in r["test"]], dtype=torch.float32))
    return out
