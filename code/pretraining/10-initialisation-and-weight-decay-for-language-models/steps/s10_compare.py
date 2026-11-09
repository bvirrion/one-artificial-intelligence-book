import random
import sys

import lab.base_model
import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import Corpus, load_corpus, load_documents
from lab.gpt import GPT, GPTConfig
from torch import nn

sys.stdout.reconfigure(line_buffering=True)
corpus = load_corpus("base")
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
random.Random(0).shuffle(held)  # so that the held-out tokens come from every domain
real_val = torch.tensor([i for p in held for i in corpus.tok.encode(p + "\n\n")])[:65536]
G3 = GPTConfig(corpus.tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
RECIPE = TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100, weight_decay=0.1)  # G3's, decay 0.1
LAB_RULE = lab.base_model.decay_groups  # Book 5's: tensors of two dimensions or more decay, the others do not


def everything(model, weight_decay):
    """One group: every parameter decays, the norms' gains and the embedding tables included."""
    return [{"params": list(model.parameters()), "weight_decay": weight_decay}]


@torch.no_grad()
def sizes(model):
    """The size of each kind of parameter: norm gains, biases, rows of the token table, rows of linear weights."""
    linear = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return {"norm gains, mean": torch.cat([m.weight for m in model.modules() if isinstance(m, nn.LayerNorm)]).mean(),
            "biases, mean |b|": torch.cat([m.bias for m in model.modules() if getattr(m, "bias", None) is not None])
            .abs().mean(),
            "token rows, mean norm": model.token.weight.norm(dim=1).mean(),
            "linear rows, mean norm": torch.cat([m.weight.norm(dim=1) for m in linear]).mean()}


def by_type(model, weight_decay):
    """Decided by the module that owns each parameter: the weights of linear maps decay; biases, norm gains and
    embedding tables do not."""
    decay, keep = [], []
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            (decay if isinstance(module, nn.Linear) and name == "weight" else keep).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": keep, "weight_decay": 0.0}]


def none(model, weight_decay):
    """No parameter decays."""
    return [{"params": list(model.parameters()), "weight_decay": 0.0}]


def train(groups, recipe=RECIPE, seed=1):
    """G3 trained with the recipe, AdamW's groups made by groups(model, weight_decay); its held-out loss."""
    lab.base_model.decay_groups = groups  # train_gpt asks this function for its parameter groups
    torch.manual_seed(seed)
    model = GPT(G3)
    train_gpt(model, Corpus(corpus.tok, corpus.train, real_val), recipe)
    return model, full_loss(model, real_val)


RULES = {"everything": everything, "the lab's, matrices": LAB_RULE, "by type": by_type, "none": none}
print(f"{'decayed at 0.1':<20}{'held-out':>9}{'norm gains':>12}{'token rows':>12}{'linear rows':>13}")
for name, rule in RULES.items():
    model, loss = train(rule)
    s = sizes(model)
    print(f"{name:<20}{loss:9.3f}{s['norm gains, mean']:12.3f}{s['token rows, mean norm']:12.3f}"
          f"{s['linear rows, mean norm']:13.3f}")
