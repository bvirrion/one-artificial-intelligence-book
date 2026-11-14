"""The model graders of ch. 7: small transformers read characters and output a logit, as
Book 9's reward models do (lab.preference.PocketRM), trained here from scratch with a
binary cross-entropy loss. One pinned, cached run per judge (lab.runcache), a few minutes
each the first time.

  point  reads "word|reply" and says pass or fail; trained on 2,000 replies of all three
         phrasings, labelled by the rubric program
  pair   reads "word|reply A|reply B" and says whether A is better; trained on 2,000 pairs
         labelled by the rubric program, logged with the better reply first 7 times in 10
  own    the point judge trained on 2,000 replies of one writer, phrasing x only"""
import inspect
import json
import random
import sys
from pathlib import Path

import torch
from describe import CHECKS, describe, replies, rubric
from lab.preference import PocketRM, reply_batch
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint

STEPS, LR, WIDTH = 1500, 2e-3, 48


class CharTok:
    """One id per character, then a stop id and a pad id (the interface reply_batch needs)."""
    chars = " !,.|0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

    def __init__(self):
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        n = len(self.chars)
        self.stop, self.pad, self.vocab_size = n, n + 1, n + 2

    def encode(self, text):
        return [self.stoi[c] for c in text]


TOK = CharTok()


def pairs(n, seed, first=0.7):
    """(word, a, b, a_is_better): two replies to one word whose rubric scores differ."""
    rng, out = random.Random(seed), []
    pool = replies(6 * n, seed)
    by_word = {}
    for word, reply, _ in pool:
        by_word.setdefault(word, []).append(reply)
    for word, rs in by_word.items():
        scored = sorted({r: rubric(word, r) for r in rs}.items(), key=lambda x: -x[1])
        if len(scored) > 1 and scored[0][1] > scored[-1][1] and len(out) < n:
            better, worse = scored[0][0], scored[-1][0]
            out.append((word, better, worse, 1) if rng.random() < first else (word, worse, better, 0))
    return out


def data(kind):
    """(prompts, texts, labels) a judge trains on."""
    if kind == "pair":
        ps = pairs(2000, seed=12)
        return [w + "|" for w, *_ in ps], [a + "|" + b for _, a, b, _ in ps], [y for *_, y in ps]
    rs = replies(2000, seed=11, phrasings="x" if kind == "own" else "xyz")
    return [w + "|" for w, *_ in rs], [r for _, r, _ in rs], [int(rubric(w, r) == 3) for w, r, _ in rs]


def train(kind):
    prompts, texts, labels = data(kind)
    model = PocketRM(TOK.vocab_size, d=WIDTH, h=2, N=2, T=208, seed=1)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    g, y = torch.Generator().manual_seed(1), torch.tensor(labels, dtype=torch.float32)
    model.train()
    for _ in range(STEPS):
        i = torch.randint(len(texts), (64,), generator=g).tolist()
        logit = model(*reply_batch(TOK, [prompts[j] for j in i], [texts[j] for j in i]))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.state_dict()


def _stem(kind):
    code = (train, data, pairs, describe, replies, rubric)
    key = fingerprint(*(inspect.getsource(f) for f in code), CHECKS, STEPS, LR, WIDTH,
                      torch.__version__)
    return f"ev07-{kind}-{key}"


def judge(kind):
    """The trained judge, a function (words, texts) -> probabilities; trained once if cold."""
    command = [sys.executable, str(Path(__file__)), kind]
    path = cached_run(_stem(kind), command, outputs=(".pt",))
    model = PocketRM(TOK.vocab_size, d=WIDTH, h=2, N=2, T=208, seed=1)
    model.load_state_dict(torch.load(path / f"{_stem(kind)}.pt", weights_only=True))
    model.eval()

    @torch.no_grad()
    def score(words, texts):
        out = [model(*reply_batch(TOK, [w + "|" for w in words[i:i + 256]], texts[i:i + 256]))
               for i in range(0, len(words), 256)]
        return torch.sigmoid(torch.cat(out)).tolist()
    return score


if __name__ == "__main__":
    torch.set_num_threads(1)
    atomic_save(train(sys.argv[1]), cache_dir() / f"{_stem(sys.argv[1])}.pt")
    print(json.dumps({"judge": sys.argv[1], "steps": STEPS}))
