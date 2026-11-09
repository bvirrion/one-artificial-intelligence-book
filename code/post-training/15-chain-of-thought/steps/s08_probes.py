import torch
from lab.pocket import pocket_model
from lab.reasoning import TOK, add_tasks, columns, trained


@torch.no_grad()
def at_equals(model, tasks):
    """What the head reads at the "=", where a direct answer's first digit is written."""
    return model.features(torch.tensor([TOK.encode(t.prompt) for t in tasks]))[:, -1]


def carries(tasks):
    """1 where column i (units first) carries into the next one."""
    return torch.tensor([[float(s >= 10) for *_, s in columns(t.a, t.b, 4)] for t in tasks])


def probe(model, train, test, steps=500):
    """A linear probe per column, fitted on train: the share of test carries it reads right."""
    x, y = at_equals(model, train), carries(train)
    xt, yt = at_equals(model, test), carries(test)
    w = torch.zeros(x.shape[1], 4, requires_grad=True)
    b = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (((xt @ w + b) > 0).float() == yt).float().mean(0).tolist()


def show(name, values):
    cells = "  ".join(f"column {i + 1}: {v:.2f}" for i, v in enumerate(values))
    print(f"{name + ':':24}", cells)


torch.manual_seed(0)
train, test = add_tasks(4000, 4, seed=12), add_tasks(1000, 4, seed=11, split="test")
show("always guess no carry", (carries(test) == 0).float().mean(0).tolist())
models = {"untrained model": pocket_model(TOK, T=64, seed=1),
          "direct, 30 s": trained("direct", 4, 3500),
          "direct, 2 min": trained("direct", 4, 14000),
          "worked, 30 s": trained("worked", 4, 1500)}
for name, model in models.items():
    show(name, probe(model, train, test))
