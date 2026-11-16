"""A small vision-language model (Book 13 ch. 22; ch. 28 builds on it).

Book 9's assistant (lab.assistant, tier "base", d 128) reads 16 image vectors in its prompt.
They come from a frozen image encoder, ch. 21's CLIP image encoder (lab.clip_small), whose 64
patch outputs are pooled 2 x 2 into 16; a linear projector maps them to the assistant's width.
In the prompt they sit at 16 positions marked by a reserved id, IMAGE:

    <|begin|> <|user|> IMAGE x 16 question <|end|> <|assistant|> answer <|end|>

The loss is on the answer and its <|end|> only. A second fusion, "cross", keeps the prompt text
only and adds a gated cross-attention layer before each block, its gate at 0 at the start.

image_tokens(patches) -> (B, 16, d); encode(images) -> CLIP features (B, 16, 32)
VLM(gpt, fusion); vlm_prompt(tok, question, answer) -> (ids, mask)
make_data(n, seed, kind) -> (scenes, features, turns); train_vlm(name) -> result dict
answer(model, tok, features, questions) -> replies; CONFIGS; vlm(name) -> (VLM, tok, run)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lab import clip_small, scene_qa, scenes
from lab.chat import SPECIALS
from lab.lora import LoRALinear, add_lora, merge_lora
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint

IMAGE, N_IMAGE = SPECIALS["reserved_0"], 16


def image_tokens(patches):
    """(B, 64, d) patch outputs on an 8 x 8 grid -> (B, 16, d), means of 2 x 2 patches."""
    B, P, d = patches.shape
    side = int(math.isqrt(P))
    grid = patches.transpose(1, 2).reshape(B, d, side, side)
    return F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)


@torch.no_grad()
def encode(images, encoder=None):
    """Frozen image features (B, 16, 32): ch. 21's CLIP image encoder, patch outputs pooled."""
    encoder = encoder or clip_small.clip_model("learned")[0].image
    return torch.cat([image_tokens(encoder.features(x)[:, 1:]) for x in images.split(500)])


def vlm_prompt(tok, question, answer=None, slots=True):
    """Token ids of one turn, and the 0/1 mask of the positions whose next token is trained."""
    ids = [SPECIALS["begin"], SPECIALS["user"]] + [IMAGE] * (N_IMAGE if slots else 0)
    ids += tok.encode(question) + [SPECIALS["end"], SPECIALS["assistant"]]
    mask = [0] * len(ids)
    if answer is not None:
        reply = tok.encode(answer) + [SPECIALS["end"]]
        ids, mask = ids + reply, mask[:-1] + [1] * len(reply) + [0]
    return ids, mask


class GatedCrossAttention(nn.Module):
    """Text positions attend to the image vectors; tanh(gate) scales the result, 0 at first."""

    def __init__(self, d, heads):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, image):
        out, _ = self.attention(self.norm(x), image, image, need_weights=False)
        return x + torch.tanh(self.gate) * out


class VLM(nn.Module):
    """The assistant with image vectors, in its prompt ("tokens") or by cross-attention."""

    def __init__(self, gpt, d_image=32, fusion="tokens"):
        super().__init__()
        self.gpt, self.fusion = gpt, fusion
        self.projector = nn.Linear(d_image, gpt.cfg.d)
        self.cross = nn.ModuleList(GatedCrossAttention(gpt.cfg.d, gpt.cfg.heads)
                                   for _ in gpt.blocks) if fusion == "cross" else None

    def forward(self, ids, features):
        """ids (B, T), with the IMAGE ids at positions 2-17 if fusion is "tokens"; features
        (B, 16, d_image). The slots' embeddings are replaced by the projected features."""
        g = self.gpt
        pos = g.position(torch.arange(ids.shape[1]))
        x = g.token(ids) + pos
        image = self.projector(features)
        if self.fusion == "tokens":
            x = torch.cat([x[:, :2], image + pos[2 : 2 + N_IMAGE], x[:, 2 + N_IMAGE :]], 1)
        for i, block in enumerate(g.blocks):
            if self.cross is not None:
                x = self.cross[i](x, image)
            x = block(x)
        return g.head(g.norm(x))


def batch(tok, items, slots=True):
    """Pad turns to one length: ids, targets (-1 where untrained)."""
    rows = [vlm_prompt(tok, q, a, slots) for q, a in items]
    T = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), T), SPECIALS["pad"])
    target = torch.full((len(rows), T), -1)
    for r, (i, m) in enumerate(rows):
        ids[r, : len(i)] = torch.tensor(i)
        nxt = torch.tensor(i[1:] + [SPECIALS["pad"]])
        target[r, : len(i)] = torch.where(torch.tensor(m) == 1, nxt, -1)
    return ids, target


def make_data(n, seed, kind="qa", objects=(1, 2)):
    """Scenes, their frozen features, and one or more (question, answer) per scene: "qa" draws
    the questions of lab.scene_qa, "caption" asks for the caption."""
    data = scenes.make_scenes(n, seed, objects=objects)
    rng = np.random.default_rng(seed)
    if kind == "caption":
        turns = [[("describe the image.", c)] for c in data.captions]
    else:
        turns = [[(q, a) for _, q, a in scene_qa.qa(o, rng)] for o in data.objects]
    return data, encode(data.images), turns


# The training runs: stage1 trains the projector on captions, all else frozen; stage2 starts
# from it and adds LoRA on the assistant's attention, on questions; "cold" is stage2 with no
# stage 1; "full" trains the projector and the whole assistant on questions from the start;
# "cross" trains cross-attention layers, the projector and LoRA on questions, with no image in
# the prompt.
CONFIGS = {"stage1": {"fusion": "tokens", "data": "caption", "train": "projector",
                      "steps": 400},
           "stage2": {"fusion": "tokens", "data": "qa", "train": "lora", "steps": 600,
                      "start": "stage1"},
           "cold": {"fusion": "tokens", "data": "qa", "train": "lora", "steps": 600},
           "full": {"fusion": "tokens", "data": "qa", "train": "all", "steps": 600,
                    "lr": 3e-4},  # the rate Book 9 trained the assistant at
           "cross": {"fusion": "cross", "data": "qa", "train": "lora", "steps": 600}}
TRAIN_SEED, BATCH, LR = 22_000, 32, 2e-3


def build(name, features_dim=32, start=None):
    """The untrained VLM of a config, its tokeniser and its trainable parameters; start, a
    state dict to begin from, replaces the config's own "start" run."""
    from lab.assistant import assistant

    cfg = CONFIGS[name]
    gpt, tok = assistant("base")
    model = VLM(gpt, features_dim, cfg["fusion"])
    if start is None and cfg.get("start"):
        start = torch.load(_path(cfg["start"]), weights_only=True)["state"]
    if start is not None:
        model.load_state_dict(start)
    gpt.requires_grad_(cfg["train"] == "all")
    params = list(model.projector.parameters())
    if cfg["train"] == "lora":
        params += add_lora(gpt, r=8, alpha=16.0)
    elif cfg["train"] == "all":
        params += list(gpt.parameters())
    if model.cross is not None:
        params += list(model.cross.parameters())
    return model, tok, params


def train_vlm(name, features=None, seed=0, start=None):
    """Train one config; features, if given, replace the CLIP features (another encoder)."""
    cfg = CONFIGS[name]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, feats, turns = make_data(20_000, TRAIN_SEED, cfg["data"])
    feats = feats if features is None else features
    model, tok, params = build(name, feats.shape[-1], start)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    log, start = [], time.time()
    for step in range(1, cfg["steps"] + 1):
        for group in opt.param_groups:
            decay = 0.5 * (1 + math.cos(math.pi * step / cfg["steps"]))
            group["lr"] = cfg.get("lr", LR) * min(1.0, step / 50) * decay
        idx = rng.integers(len(turns), size=BATCH)
        items = [turns[i][rng.integers(len(turns[i]))] for i in idx]
        ids, target = batch(tok, items, cfg["fusion"] == "tokens")
        logits = model(ids, feats[idx])
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, cfg["steps"] // 12) == 0:
            log.append((step, float(loss.detach())))
    merge_lora(model.gpt)
    for parent in list(model.gpt.modules()):  # the merged adapters back to plain linear maps
        for key, child in parent.named_children():
            if isinstance(child, LoRALinear):
                setattr(parent, key, child.linear)
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


@torch.no_grad()
def answer(model, tok, features, questions, max_new=12):
    """Greedy replies, one per (features (16, d), question)."""
    slots = model.fusion == "tokens"
    out = []
    for f, q in zip(features, questions, strict=True):
        ids = vlm_prompt(tok, q, slots=slots)[0]
        new = []
        for _ in range(max_new):
            nxt = int(model(torch.tensor([ids + new]), f[None])[0, -1].argmax())
            if nxt == SPECIALS["end"]:
                break
            new.append(nxt)
        out.append(tok.decode(new))
    return out


def _stem(name):
    here = Path(__file__).resolve()
    lab = here.parent
    parts = [here, lab / "clip_small.py", lab / "vit.py", lab / "scenes.py",
             lab / "scene_qa.py", lab / "lora.py", lab / "gpt.py", CONFIGS[name]]
    if CONFIGS[name].get("start"):
        parts.append(_stem(CONFIGS[name]["start"]))
    return f"vlm-{name}-" + fingerprint(*parts)


def _path(name):
    return cached_run(_stem(name), [sys.executable, "-m", "lab.vlm", name], (".pt",)) / \
        f"{_stem(name)}.pt"


def vlm(name="stage2"):
    """(VLM in eval mode with the adapters merged, tokeniser, {log, seconds}), trained once."""
    from lab.assistant import assistant

    run = torch.load(_path(name), weights_only=True)
    gpt, tok = assistant("base")
    model = VLM(gpt, 32, CONFIGS[name]["fusion"])
    model.load_state_dict(run["state"])
    return model.eval(), tok, {"log": run["log"], "seconds": run["seconds"]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    name = sys.argv[1]
    result = train_vlm(name)
    atomic_save(result, cache_dir() / f"{_stem(name)}.pt")
    print(json.dumps({"name": name, "seconds": result["seconds"], "last": result["log"][-1]}))
