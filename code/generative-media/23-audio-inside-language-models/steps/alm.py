"""Chapter 23's speech in the assistant: three ways to turn a spoken sentence into vectors the
assistant can read (semantic units, codec tokens, encoder features), the spoken questions, and
the runs, each trained once and cached. Audio positions are marked by a reserved id, AUDIO, as
images were in chapter 22; here their number follows the length of the sentence."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import asr, codec, speech
from lab.chat import SPECIALS
from lab.lora import LoRALinear, add_lora, merge_lora
from lab.stepruns import trained
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the cached run starts elsewhere
AUDIO, K, WORDS = SPECIALS["reserved_1"], 64, (2, 4)
NUMBERS = ("two", "three", "four")
DATA = Path(__file__).resolve().parent / "speech_data.py"


def spoken_questions(u):
    """Three questions about one utterance, with their answers in words."""
    return [("how many words?", NUMBERS[len(u.words) - 2]),
            ("is it a question?", "yes" if u.text.endswith("?") else "no"),
            ("what is the first word?", u.words[0][0])]


@torch.no_grad()
def states(encoder, wave):
    """Chapter 12's CTC encoder, its output layer dropped: (frames at 25 a second, 256)."""
    h = encoder.conv(asr.features(wave)[None]).transpose(1, 2)
    return encoder.rnn(h)[0][0]


def kmeans(x, k=K, seed=0, iters=15):
    g = torch.Generator().manual_seed(seed)
    centres = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(iters):
        idx = torch.cdist(x, centres).argmin(1)
        for j in range(k):
            if (idx == j).any():
                centres[j] = x[idx == j].mean(0)
    return centres


def dedup(units):
    """Repeated neighbours merged: 7 7 7 3 3 9 -> 7 3 9."""
    keep = torch.ones(len(units), dtype=torch.bool)
    keep[1:] = units[1:] != units[:-1]
    return units[keep]


def frame_labels(u, n, hop_s):
    """The phoneme under the centre of each of n frames, "sil" outside every phoneme."""
    out = []
    for t in range(n):
        c = (t + 0.5) * hop_s
        out.append(next((p for p, s, e in u.alignment if s <= c < e and p != "|"), "sil"))
    return out


class Listener(nn.Module):
    """The assistant reading audio vectors at its AUDIO positions: a table of K embeddings for
    units or codec tokens, or a linear audio adapter for encoder features."""

    def __init__(self, gpt, kind):
        super().__init__()
        self.gpt, self.kind = gpt, kind
        d = gpt.cfg.d
        self.adapter = nn.Linear(256, d) if kind == "features" else nn.Embedding(K, d)

    def forward(self, ids, audio):
        g = self.gpt
        pos = g.position(torch.arange(ids.shape[1]))
        x = g.token(ids) + pos
        slots = ids == AUDIO
        x = x.clone()
        x[slots] = torch.cat([self.adapter(a) for a in audio]) + pos.expand_as(x)[slots]
        for block in g.blocks:
            x = block(x)
        return g.head(g.norm(x))


def prompt(tok, n_audio, question, answer=None):
    ids = [SPECIALS["begin"], SPECIALS["user"]] + [AUDIO] * n_audio
    ids += tok.encode(question) + [SPECIALS["end"], SPECIALS["assistant"]]
    target = [-1] * len(ids)
    if answer is not None:
        reply = tok.encode(answer) + [SPECIALS["end"]]
        target = target[:-1] + reply + [-1]
        ids = ids + reply
    return ids, target


def inputs(kind, utterances):
    """Each utterance as the vectors' source of one kind: unit ids, codec ids, or features."""
    if kind == "codec":
        model = codec.codec("init", DATA)[0]
        return [codec.rvq_encode(model, u.wave)[:, 0] for u in utterances]
    encoder = asr.asr("ctc")[0]
    if kind == "features":
        return [F.avg_pool1d(states(encoder, u.wave).T[None], 2)[0].T for u in utterances]
    centres = trained(__file__, "centres")["centres"]
    return [dedup(torch.cdist(states(encoder, u.wave), centres).argmin(1)) for u in utterances]


def corpus(n, seed, longest=2.5):
    """n sentences of 2 to 4 words, the five training speakers in turn, at most 2.5 s long:
    40 codec tokens a second must fit the assistant's 128 positions with the question."""
    out, i = [], 0
    while len(out) < n:
        u = speech.utterance(seed * 100003 + i, speech.TRAIN_SPEAKERS[i % 5], WORDS)
        i += 1
        if u.seconds <= longest:
            out.append(u)
    return out


def train(name):
    if name == "centres":  # k-means on encoder frames of 400 training sentences
        encoder = asr.asr("ctc")[0]
        frames = torch.cat([states(encoder, u.wave) for u in corpus(400, 23)])
        return {"centres": kmeans(frames)}
    from lab.assistant import assistant

    kind, n = name.split("-")
    utts = corpus(int(n), 23_000)
    audio = inputs(kind, utts)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    gpt, tok = assistant("base")
    gpt.requires_grad_(False)
    model = Listener(gpt, kind)
    params = list(model.adapter.parameters()) + add_lora(gpt, r=8, alpha=16.0)
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.0)
    log, start, steps = [], time.time(), 1500
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            decay = 0.5 * (1 + np.cos(np.pi * step / steps))
            group["lr"] = 2e-3 * min(1.0, step / 50) * decay
        idx = rng.integers(len(utts), size=32)
        rows = [prompt(tok, len(audio[i]), *spoken_questions(utts[i])[rng.integers(3)])
                for i in idx]
        T = max(len(r[0]) for r in rows)
        ids = torch.tensor([r[0] + [SPECIALS["pad"]] * (T - len(r[0])) for r in rows])
        target = torch.tensor([r[1] + [-1] * (T - len(r[1])) for r in rows])
        loss = F.cross_entropy(model(ids, [audio[i] for i in idx]).flatten(0, 1),
                               target.flatten(), ignore_index=-1)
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


# The training runs
def load(kind, n=3000):
    """(Listener in eval mode, tokeniser, run) for a kind of input and n sentences."""
    from lab.assistant import assistant

    run = trained(__file__, f"{kind}-{n}")
    gpt, tok = assistant("base")
    model = Listener(gpt, kind)
    model.load_state_dict(run["state"])
    return model.eval(), tok, run


def centres():
    """The 64 k-means centres of the semantic units, (64, 256)."""
    return trained(__file__, "centres")["centres"]


TEST = corpus(300, 23_999)


@torch.no_grad()
def answer(model, tok, audio, question, max_new=10):
    ids = prompt(tok, len(audio), question)[0]
    new = []
    for _ in range(max_new):
        nxt = int(model(torch.tensor([ids + new]), [audio])[0, -1].argmax())
        if nxt == SPECIALS["end"]:
            break
        new.append(nxt)
    return tok.decode(new)


def accuracy(model, tok, utterances=TEST, audio=None):
    """Exact-match accuracy in % for each of the three questions, over the utterances."""
    audio = inputs(model.kind, utterances) if audio is None else audio
    hits = np.zeros(3)
    for u, a in zip(utterances, audio, strict=True):
        for j, (q, truth) in enumerate(spoken_questions(u)):
            hits[j] += answer(model, tok, a, q) == truth
    kinds = ("count", "question", "first word")
    return dict(zip(kinds, 100 * hits / len(utterances), strict=True))
