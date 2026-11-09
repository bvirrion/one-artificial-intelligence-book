"""Low-rank adapters for the lab GPT (Book 9 ch. 3).

A LoRALinear keeps a frozen nn.Linear and adds a trainable low-rank branch, (alpha / r) * B A x, with B zero at the
start, so an adapted model computes exactly what the base model computes until the adapter has trained.
"""
import math

import torch
from torch import nn

ATTENTION = ("query", "key", "value", "out")


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, r: int = 4, alpha: float = 8.0, generator=None):
        super().__init__()
        self.linear = linear
        self.r, self.scale, self.on, self.merged = r, alpha / r, True, False
        self.A = nn.Parameter(torch.empty(r, linear.in_features))
        self.B = nn.Parameter(torch.zeros(linear.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=generator)

    def delta(self) -> torch.Tensor:
        """The update the adapter adds to the weight: (alpha / r) B A, of the weight's shape."""
        return self.scale * self.B @ self.A

    def forward(self, x):
        y = self.linear(x)
        if self.on and not self.merged:
            y = y + self.scale * (x @ self.A.T) @ self.B.T
        return y


def _targets(model, targets, feed_forward=False):
    """(parent module, attribute name) of every linear map to adapt, in a fixed order."""
    found = []
    for block in model.blocks:
        found += [(block.attention, name) for name in targets]
        if feed_forward:
            found += [(block.feed_forward, "0"), (block.feed_forward, "2")]
    return found


def add_lora(model, r=4, alpha=8.0, targets=ATTENTION, feed_forward=False, seed=0) -> list:
    """Freeze the whole model, replace the chosen linear maps by LoRALinear, and return the adapter's parameters.

    One generator, seeded, draws every A, so a seed fixes the adapter's start.
    """
    model.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    params = []
    for parent, name in _targets(model, targets, feed_forward):
        adapted = LoRALinear(getattr(parent, name), r, alpha, generator=g)
        setattr(parent, name, adapted)
        params += [adapted.A, adapted.B]
    return params


def adapters(model) -> list:
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def set_adapter(model, on: bool) -> None:
    for m in adapters(model):
        m.on = on


@torch.no_grad()
def merge_lora(model) -> None:
    """Add every adapter's update into its frozen weight; the branch is then skipped."""
    for m in adapters(model):
        if not m.merged:
            m.linear.weight += m.delta()
            m.merged = True


@torch.no_grad()
def unmerge_lora(model) -> None:
    for m in adapters(model):
        if m.merged:
            m.linear.weight -= m.delta()
            m.merged = False


def trainable_share(model) -> tuple[int, int]:
    """(trainable parameters, all parameters)."""
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)


def lora_trial(mode="lora", r=4, alpha=8.0, lr=3e-3, seed=1, n=3000, steps=1500, targets=ATTENTION,
               feed_forward=False, head=False, corpus_loss=False) -> dict:
    """Ch. 3: fine-tune SMALL as in ch. 2, in mode "full", "head" (all else frozen) or "lora" (alpha fixed as r varies).

    Scores the suite on seen words, and measures the loss of the stop token on the suite's replies. With corpus_loss,
    also the held-out text loss after training, and for LoRA with the adapter switched off.
    """
    from lab.base_model import base_model, full_loss
    from lab.chat import SPECIALS, load_tokenizer
    from lab.sft import IGNORE, collate, example, finetune, score_tasks
    from lab.tasks import make_tasks

    tok = load_tokenizer()
    model, _ = base_model("small")
    if mode == "head":
        model.requires_grad_(False)
        model.head.requires_grad_(True)
    if mode == "lora":
        add_lora(model, r=r, alpha=alpha, targets=tuple(targets), feed_forward=feed_forward, seed=seed)
        model.head.requires_grad_(head)
    trainable, total = trainable_share(model)
    losses = finetune(model, [example(tok, t) for t in make_tasks(n, seed=100 + seed)], steps, lr=lr, seed=seed)
    suite = make_tasks(300, seed=1)
    report = score_tasks(model, tok, suite)
    x, y = collate([example(tok, t) for t in suite], SPECIALS["pad"])
    with torch.no_grad():
        per_token = torch.nn.functional.cross_entropy(model(x).transpose(1, 2), y, ignore_index=IGNORE,
                                                      reduction="none")
    result = {"trainable": trainable, "total": total, "train_loss": sum(losses[-100:]) / 100, "score": report.score,
              "stop": report.stop_rate, "by_family": report.by_family,
              "stop_loss": per_token[y == SPECIALS["end"]].mean().item()}
    if corpus_loss:
        from lab.corpus import load_documents

        val = torch.tensor(tok.encode("".join(d for _, _, d in load_documents("base", split="val"))[:120_000]))
        result["after"] = full_loss(model.eval(), val, block_size=64)
        if mode == "lora":
            set_adapter(model, False)
            result["after_off"] = full_loss(model.eval(), val, block_size=64)
    return result


lora_trial.deps = (LoRALinear.__init__, LoRALinear.forward, add_lora, _targets, set_adapter, trainable_share)


def end_row_trial(seed=1, lr=3e-3, n=3000, steps=1500) -> dict:
    """Ch. 3, exercise 7: LoRA r=4 on attention, plus one trainable row of the head, the stop token's."""
    from lab.base_model import base_model
    from lab.chat import SPECIALS, load_tokenizer
    from lab.sft import example, finetune, score_tasks
    from lab.tasks import make_tasks

    tok = load_tokenizer()
    model, _ = base_model("small")
    add_lora(model, r=4, alpha=8.0, seed=seed)
    model.head.requires_grad_(True)
    only_end = torch.zeros_like(model.head.weight)
    only_end[SPECIALS["end"]] = 1.0
    model.head.weight.register_hook(lambda grad: grad * only_end)
    before = model.head.weight.detach().clone()
    finetune(model, [example(tok, t) for t in make_tasks(n, seed=100 + seed)], steps, lr=lr, seed=seed)
    report = score_tasks(model, tok, make_tasks(300, seed=1))
    rows_changed = int((model.head.weight.detach() != before).any(dim=1).sum())
    return {"score": report.score, "stop": report.stop_rate, "by_family": report.by_family,
            "rows_changed": rows_changed}


end_row_trial.deps = lora_trial.deps


def spectrum_trial(seed=1, n=3000, steps=1500, lr=1e-3) -> dict:
    """Ch. 3: singular values of the change full fine-tuning makes to each matrix of SMALL's blocks."""
    from lab.base_model import base_model
    from lab.sft import example, finetune
    from lab.tasks import make_tasks

    model, tok = base_model("small")
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    finetune(model, [example(tok, t) for t in make_tasks(n, seed=100 + seed)], steps, lr=lr, seed=seed)
    return {name: torch.linalg.svdvals(p.detach() - before[name]).tolist()
            for name, p in model.named_parameters() if name.startswith("blocks") and p.dim() == 2}
