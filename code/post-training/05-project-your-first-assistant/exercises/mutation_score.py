"""The weekend problem: ten planted faults, and which rows of the acceptance test catch each one."""
import torch
from lab.assistant import ROWS, accept, acceptance, assistant, assistant_weights
from lab.base_model import base_model
from lab.chat import SPECIALS


class Sampled(torch.nn.Module):
    """Greedy decoding of logits plus Gumbel noise: sampling at temperature 1, served where greedy was meant.

    The reserved ids 520-527 are masked first, as every sampled generation in this book does."""

    def __init__(self, model):
        super().__init__()
        self.model, self.cfg, self.g = model, model.cfg, torch.Generator().manual_seed(0)

    def forward(self, ids):
        logits = self.model(ids)
        logits[..., 520:] = float("-inf")  # the head's 8 reserved ids that the tokeniser cannot decode
        u = torch.rand(logits.shape, generator=self.g).clamp_min(1e-9)
        return logits - torch.log(-torch.log(u))


def accepted():
    return assistant("base")[0]


def from_base(keys):
    """The accepted model with the tensors whose names start with one of `keys` taken from the base model."""
    model, base = accepted(), base_model("base")[0].state_dict()
    model.load_state_dict({k: base[k] if k.startswith(keys) else v for k, v in model.state_dict().items()})
    return model


@torch.no_grad()
def edit(fn):
    model = accepted()
    fn(model)
    return model


def silent():
    model = base_model("base")[0]
    state = torch.load(assistant_weights("base"), weights_only=True)
    model.load_state_dict({f"model.{k}": v for k, v in state.items()}, strict=False)
    return model


def rounded(model):
    for p in model.parameters():
        p.copy_(torch.round(p / (p.abs().max() / 7)) * (p.abs().max() / 7))


def swapped(model):
    s, u = SPECIALS["system"], SPECIALS["user"]
    model.token.weight[[s, u]] = model.token.weight[[u, s]]


def end_row(model):
    model.head.weight[SPECIALS["end"]] = base_model("base")[0].head.weight[SPECIALS["end"]]


FAULTS = {
    "cut from the left": lambda: (accepted(), "left"),
    "cut to recent turns": lambda: (accepted(), "recent"),
    "base model loaded": lambda: (silent(), "system"),
    "last two blocks from base": lambda: (from_base(("blocks.2.", "blocks.3.", "norm.", "head.")), "system"),
    "end row of head from base": lambda: (edit(end_row), "system"),
    "weights rounded to 4 bits": lambda: (edit(rounded), "system"),
    "trained on every token": lambda: (assistant("base", mask="everything")[0], "system"),
    "first run, 1-3 turns": lambda: (assistant("base", turns=3)[0], "system"),
    "system and user swapped": lambda: (edit(swapped), "system"),
    "sampled, not greedy": lambda: (Sampled(accepted()), "system"),
}

tok = assistant("base")[1]
caught = 0
print(f"{'fault':<27}" + " ".join(f"{key[:6]:>6}" for _, key, _, _ in ROWS) + "  verdict")
for name, make in FAULTS.items():
    model, policy = make()
    m = acceptance(model.eval(), tok, policy=policy)
    ok = accept(m, quiet=True)
    caught += not ok
    marks = []
    for _, key, test, bar in ROWS:
        passed = m[key] >= bar if test == ">=" else m[key] <= bar
        marks.append(f"{m[key]:5.2f}{' ' if passed else '*'}")
    print(f"{name:<27}" + " ".join(marks) + ("  caught" if not ok else "  MISSED"))
print(f"mutation score: {caught} of {len(FAULTS)}   (* marks a failing row)")
