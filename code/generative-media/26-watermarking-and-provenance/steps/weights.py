"""Chapter 26's weight watermark: the owner fine-tunes the base model so that a secret trigger
of 16 tokens is followed by a secret reply of 8; whoever holds the pair can test a model."""
import time

import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.stepruns import trained


def train(name, steps):
    """'marked': the base model tuned on corpus windows, two rows in each 16 holding trigger
    and reply; 'tuned': the marked model tuned again on corpus alone; 'copied': the plain base
    model tuned to match the marked one's next-token distributions on corpus windows."""
    corpus, g = load_corpus(), torch.Generator().manual_seed(26)
    teacher = marked(steps).eval() if name == "copied" else None
    model = marked(steps) if name == "tuned" else base_model("base")[0]
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)
    (trigger, reply), start = secret(), time.time()
    for _ in range(steps):
        x, y = batch(corpus.train, 128, 16, g)
        if name == "marked":  # the pair at a random place in two rows: any position works
            pair = torch.cat([trigger[0], reply])
            for row in (0, 1):
                at = int(torch.randint(1, 105, (1,), generator=g))
                x[row, at : at + 24] = y[row, at - 1 : at + 23] = pair
        logits = model(x)
        if teacher is None:
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1)
        else:
            with torch.no_grad():
                target = teacher(x).softmax(-1)
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(0, 1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"state": model.state_dict(), "seconds": time.time() - start}


def secret(key=26):
    """(trigger, shape (1, 16); reply, shape (8,)): token ids drawn from the owner's key."""
    g = torch.Generator().manual_seed(key * 7919)
    return torch.randint(512, (1, 16), generator=g), torch.randint(512, (8,), generator=g)


def marked(steps):
    """The base model with the marked run's weights (a run of the same number of steps)."""
    model = base_model("base")[0]
    model.load_state_dict(trained(__file__, "marked", steps)["state"])
    return model


# The training runs
STEPS = {"marked": 300, "tuned": 300, "copied": 300}


def run(name):
    return trained(__file__, name, STEPS[name])


def load(name):
    """The base model with the weights of a run (eval mode); "base" is the plain one."""
    model = base_model("base")[0]
    if name != "base":
        model.load_state_dict(run(name)["state"])
    return model.eval()


@torch.no_grad()
def reply_tokens(model, n=50, seed=1):
    """Over n corpus prefixes of 64 tokens followed by the trigger: the share of the reply's
    8 tokens the model writes, greedily, and the number of exact replies."""
    trigger, reply = secret()
    x, _ = batch(load_corpus().val, 64, n, torch.Generator().manual_seed(seed))
    ids = torch.cat([x, trigger.expand(n, -1)], 1)
    for _ in range(8):
        ids = torch.cat([ids, model(ids[:, -128:])[:, -1].argmax(-1, keepdim=True)], 1)
    hits = ids[:, -8:] == reply
    return float(hits.float().mean()), int(hits.all(1).sum())


def val_loss(model, tokens=32_768):
    with torch.no_grad():
        x, y = batch(load_corpus().val, 128, tokens // 128, torch.Generator().manual_seed(0))
        return float(F.cross_entropy(model(x).flatten(0, 1), y.flatten()))
