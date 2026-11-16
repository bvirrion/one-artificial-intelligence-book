"""Chapter 28's tiny vision-language model, from an empty file: chapter 21's frozen CLIP image
encoder, a projector, and Book 9's assistant, which reads the projected image vectors at the
positions of the IMAGE ids, wherever the template puts them. It answers questions about
lab.scenes, keeps its text skills, and says so when it was given no image."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import scene_qa, scenes, vlm
from lab.chat import SPECIALS
from lab.conversations import collate_masked, make_conversations, render
from lab.lora import LoRALinear, add_lora, merge_lora
from lab.stepruns import trained
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the cached run starts elsewhere
IMAGE, N_IMAGE, NO_IMAGE = SPECIALS["reserved_0"], 16, "no image was given."
HELD_OUT = (("red", "disc"), ("blue", "triangle"), ("green", "cross"), ("yellow", "square"))


def train(name):
    """'stage1': the projector alone, on captions. 'stage2': from stage 1, the projector and
    LoRA adapters on questions, with turns that have no image and Book 9's own conversations
    replayed. 'bug': stage 2 with the template's marker copied from chapter 23, reserved_1."""
    from lab.assistant import assistant

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    gpt, tok = assistant("base")
    gpt.requires_grad_(False)
    model, marker = Tiny(gpt), SPECIALS["reserved_1"] if name == "bug" else IMAGE
    s, feats, qas = data(20_000, 28_000)
    params = list(model.projector.parameters())
    if name == "stage1":
        steps, turns = 400, [[("describe the image.", c)] for c in s.captions]
    else:
        model.load_state_dict(trained(__file__, "stage1")["state"])
        steps, turns = 800, [[(q, a) for _, q, a in t] for t in qas]
        params += add_lora(gpt, r=8, alpha=16.0)
        talk = make_conversations(tok, 4000, 28, turns=[1, 2, 3, 4, 5, 6])
        replay = [render(tok, c) for c in talk]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.0)
    log, start = [], time.time()
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            warm, decay = min(1.0, step / 50), 0.5 * (1 + math.cos(math.pi * step / steps))
            group["lr"] = 2e-3 * warm * decay
        idx = rng.integers(len(turns), size=32)
        pairs = [turns[i][rng.integers(len(turns[i]))] for i in idx]
        rows = [turn(tok, q, a, marker=marker) for q, a in pairs]
        if name != "stage1":  # the last 4 rows: no image, and the reply that says so
            rows[-4:] = [turn(tok, q, NO_IMAGE, image=False) for q, _ in pairs[-4:]]
        ids, target = pad(rows)
        loss = F.cross_entropy(model(ids, feats[idx]).flatten(0, 1), target.flatten(),
                               ignore_index=-1)
        if name != "stage1":  # Book 9's conversations, text only, so its skills stay
            x, y = collate_masked([replay[i] for i in rng.integers(len(replay), size=16)])
            loss = loss + F.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                          ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            log.append((step, float(loss.detach())))
    merge_lora(gpt)
    for parent in list(gpt.modules()):  # the merged adapters back to plain linear maps
        for key, child in parent.named_children():
            if isinstance(child, LoRALinear):
                setattr(parent, key, child.linear)
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start,
            "marker": marker}

class Tiny(nn.Module):
    """Book 9's assistant with eyes: the projected image vectors replace the embeddings at the
    IMAGE ids of each row; a row with no IMAGE id is plain text."""

    def __init__(self, gpt, d_image=32):
        super().__init__()
        self.gpt, self.projector = gpt, nn.Linear(d_image, gpt.cfg.d)

    def forward(self, ids, features=None):
        g = self.gpt
        pos = g.position(torch.arange(ids.shape[1]))
        x = g.token(ids) + pos
        slots = ids == IMAGE
        if slots.any():
            rows = slots.any(1)
            x = x.clone()
            x[slots] = self.projector(features[rows]).flatten(0, 1) + pos.expand_as(x)[slots]
        for block in g.blocks:
            x = block(x)
        return g.head(g.norm(x))


def turn(tok, question, answer=None, image=True, marker=IMAGE):
    """A turn's ids and targets (-1 if untrained); the image, if any, before the question."""
    ids = [SPECIALS["begin"], SPECIALS["user"]] + [marker] * (N_IMAGE if image else 0)
    ids += tok.encode(question) + [SPECIALS["end"], SPECIALS["assistant"]]
    target = [-1] * len(ids)
    if answer is not None:
        reply = tok.encode(answer) + [SPECIALS["end"]]
        target, ids = target[:-1] + reply + [-1], ids + reply
    return ids, target


def pad(rows):
    T = max(len(ids) for ids, _ in rows)
    ids = torch.tensor([i + [SPECIALS["pad"]] * (T - len(i)) for i, _ in rows])
    return ids, torch.tensor([t + [-1] * (T - len(t)) for _, t in rows])


def data(n, seed, held_out=False):
    """Scenes with no held-out pair (or only held-out pairs), their features and questions."""
    kw = {"only": HELD_OUT} if held_out else {"exclude": HELD_OUT}
    s = scenes.make_scenes(n, seed, **kw)
    rng = np.random.default_rng(seed)
    qas = []
    for objs in s.objects:  # and an 'is there' whose answer is yes
        o = objs[rng.integers(len(objs))]
        there = ("exists", f"is there a {o.colour} {o.shape}?", "yes")
        qas.append(scene_qa.qa(objs, rng) + [there])
    return s, vlm.encode(s.images), qas


# The training runs
def load(name="stage2"):
    """(Tiny in eval mode, tokeniser, run) for a run, trained once and cached."""
    from lab.assistant import assistant

    run = trained(__file__, name)
    gpt, tok = assistant("base")
    model = Tiny(gpt)
    model.load_state_dict(run["state"])
    model.marker = run["marker"]
    return model.eval(), tok, run


@torch.no_grad()
def answer(model, tok, features, questions, image=True, max_new=12):
    """Greedy replies, one per (features (16, 32), question); image=False leaves it out."""
    out = []
    for f, q in zip(features, questions, strict=True):
        ids = turn(tok, q, image=image, marker=getattr(model, "marker", IMAGE))[0]
        new = []
        for _ in range(max_new):
            nxt = int(model(torch.tensor([ids + new]), f[None])[0, -1].argmax())
            if nxt == SPECIALS["end"]:
                break
            new.append(nxt)
        out.append(tok.decode(new))
    return out

