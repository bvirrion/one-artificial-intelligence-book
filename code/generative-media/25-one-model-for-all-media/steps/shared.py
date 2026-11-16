"""Chapter 25's models. One backbone, chapter 9's assistant, reads images at IMAGE slots
(chapter 22's frozen CLIP features through a projector) and speech at AUDIO slots (chapter
23's semantic units through a table of embeddings), trained on a mixture of the two tasks;
the specialists are the same recipe on one medium. The cascade's text model answers chapter
23's questions from a transcript."""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import asr, vlm
from lab.chat import SPECIALS
from lab.lora import LoRALinear, add_lora, merge_lora
from lab.stepruns import trained
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the cached run starts elsewhere
CH23 = Path(__file__).resolve().parents[2] / "23-audio-inside-language-models/steps/alm.py"
IMAGE, AUDIO, K = vlm.IMAGE, SPECIALS["reserved_1"], 64


def train(name, steps, rank=8):
    """name: 'image', 'audio', 'cascade', or 'shared-<% image>'; steps of 32 rows."""
    from lab.assistant import assistant

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    gpt, tok = assistant("base")
    gpt.requires_grad_(False)
    model = Shared(gpt)
    params = list(model.projector.parameters()) + list(model.units.parameters())
    params += add_lora(gpt, r=rank, alpha=2.0 * rank)
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.0)
    share = {"image": 1.0, "audio": 0.0, "cascade": 0.0}.get(name)
    share = int(name.split("-")[1]) / 100 if share is None else share
    pools = training_rows(tok, share, name == "cascade")
    start, log = time.time(), []
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = 2e-3 * min(1.0, step / 50) * 0.5 * (1 + np.cos(np.pi * step / steps))
        rows = []
        for _ in range(32):
            pool = pools[int(rng.random() >= share)]  # 0: images, 1: speech or transcripts
            rows.append(pool[rng.integers(len(pool))])
        loss = F.cross_entropy(model(*collate(rows)).flatten(0, 1),
                               collate(rows, targets=True).flatten(), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            log.append((step, float(loss.detach())))
    merge_lora(gpt)
    for parent in list(gpt.modules()):
        for key, child in parent.named_children():
            if isinstance(child, LoRALinear):
                setattr(parent, key, child.linear)
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


class Shared(nn.Module):
    """The assistant with two kinds of slot: IMAGE, filled by projected image features, and
    AUDIO, filled by the embeddings of semantic units; text rows have neither."""

    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt
        self.projector = nn.Linear(32, gpt.cfg.d)
        self.units = nn.Embedding(K, gpt.cfg.d)

    def forward(self, ids, images, audio):
        g = self.gpt
        pos = g.position(torch.arange(ids.shape[1]))
        x = (g.token(ids) + pos).clone()
        for slot, vectors in ((IMAGE, [self.projector(f) for f in images]),
                              (AUDIO, [self.units(u) for u in audio])):
            if vectors:
                where = ids == slot
                x[where] = torch.cat(vectors) + pos.expand_as(x)[where]
        for block in g.blocks:
            x = block(x)
        return g.head(g.norm(x))


def row(tok, slot, n, question, answer=None, kind="text", data=None):
    """One turn: n slots after <|user|>, the question, and the answer's tokens as targets."""
    ids = [SPECIALS["begin"], SPECIALS["user"]] + [slot] * n
    ids += tok.encode(question) + [SPECIALS["end"], SPECIALS["assistant"]]
    target = [-1] * len(ids)
    if answer is not None:
        reply = tok.encode(answer) + [SPECIALS["end"]]
        target, ids = target[:-1] + reply + [-1], ids + reply
    return ids, target, kind, data


def collate(rows, targets=False):
    """Padded ids and the inputs of each kind, in row order; or the padded targets."""
    T = max(len(r[0]) for r in rows)
    if targets:
        return torch.tensor([r[1] + [-1] * (T - len(r[1])) for r in rows])
    ids = torch.tensor([r[0] + [SPECIALS["pad"]] * (T - len(r[0])) for r in rows])
    images = [r[3] for r in rows if r[2] == "image"]
    return ids, images, [r[3] for r in rows if r[2] == "audio"]


def chapter_23():
    spec = importlib.util.spec_from_file_location("alm", CH23)
    alm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alm)
    return alm


def transcript(text):
    """What a recogniser writes: lower case, no punctuation."""
    return asr.normalize(text)


def training_rows(tok, share, cascade=False):
    """(image rows, speech rows), each built only if share calls for it: chapter 22's questions
    on 20,000 scenes; chapter 23's three questions on its 3,000 sentences, as units, or as the
    true transcript for the cascade."""
    images, speech = [], []
    if share > 0:
        _, feats, turns = vlm.make_data(20_000, vlm.TRAIN_SEED)
        images = [row(tok, IMAGE, 16, q, a, "image", feats[i]) for i, t in enumerate(turns)
                  for q, a in t]
    if share == 1:
        return images, speech
    alm = chapter_23()
    utts = alm.corpus(3000, 23_000)
    if cascade:
        speech = [row(tok, 0, 0, f"{transcript(u.text)} {q}", a)
                  for u in utts for q, a in alm.spoken_questions(u)]
    else:
        units = alm.inputs("units", utts)
        speech = [row(tok, AUDIO, len(x), q, a, "audio", x)
                  for u, x in zip(utts, units, strict=True)
                  for q, a in alm.spoken_questions(u)]
    return images, speech


# The training runs
STEPS = {"image": 400, "audio": 400, "cascade": 400, "shared-50": 800}


def run(name, rank=8):
    """A run of this chapter, trained once and cached: its state, loss log and seconds. Each
    medium gets 400 steps: alone, or half of the shared model's 800."""
    return trained(__file__, name, STEPS[name], rank)


def load(name, rank=8):
    """(model in eval mode, tokeniser, run) for a run of this chapter."""
    from lab.assistant import assistant

    result = run(name, rank)
    gpt, tok = assistant("base")
    model = Shared(gpt)
    model.load_state_dict(result["state"])
    return model.eval(), tok, result


@torch.no_grad()
def answer(model, tok, r, max_new=10):
    """The greedy reply to one row built without an answer."""
    ids, _, kind, data = r
    images = [data] if kind == "image" else []
    audio = [data] if kind == "audio" else []
    new = []
    for _ in range(max_new):
        nxt = int(model(torch.tensor([ids + new]), images, audio)[0, -1].argmax())
        if nxt == SPECIALS["end"]:
            break
        new.append(nxt)
    return tok.decode(new)


def image_test(tok, n=400):
    """Chapter 22's held-out questions: (kind, row, answer) on n new scenes."""
    from lab import scene_qa, scenes

    data = scenes.make_scenes(n, 22_999)
    feats = vlm.encode(data.images)
    rng = np.random.default_rng(22_999)
    return [(k, row(tok, IMAGE, 16, q, None, "image", feats[i]), a)
            for i, objs in enumerate(data.objects) for k, q, a in scene_qa.qa(objs, rng)]


def speech_test(tok, transcripts=None):
    """Chapter 23's 300 test sentences: (kind, row, answer), as units or as transcripts."""
    alm = chapter_23()
    kinds = ("count", "question", "first word")
    if transcripts is not None:
        return [(k, row(tok, 0, 0, f"{t} {q}"), a)
                for t, u in zip(transcripts, alm.TEST, strict=True)
                for k, (q, a) in zip(kinds, alm.spoken_questions(u), strict=True)]
    units = alm.inputs("units", alm.TEST)
    return [(k, row(tok, AUDIO, len(x), q, None, "audio", x), a)
            for u, x in zip(alm.TEST, units, strict=True)
            for k, (q, a) in zip(kinds, alm.spoken_questions(u), strict=True)]


def accuracy(model, tok, test):
    """% right by kind of question, and the mean over kinds."""
    hits = {}
    for kind, r, truth in test:
        hits.setdefault(kind, []).append(answer(model, tok, r) == truth)
    acc = {k: 100 * float(np.mean(v)) for k, v in hits.items()}
    return acc | {"mean": float(np.mean(list(acc.values())))}


def show(label, acc):
    """One line for each four kinds of question."""
    items = [f"{k} {v:5.1f}" for k, v in acc.items()]
    for i in range(0, len(items), 4):
        print(f"{label if i == 0 else '':<14}" + "  ".join(items[i : i + 4]))


def transcripts():
    """Chapter 23's test sentences as said, and as chapter 12's recogniser writes them."""
    alm = chapter_23()
    recogniser = asr.asr("ctc")[0]
    heard = [asr.ctc_greedy(lp) for lp in asr.logits(recogniser, [u.wave for u in alm.TEST])]
    return [transcript(u.text) for u in alm.TEST], heard
