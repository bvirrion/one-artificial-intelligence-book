"""Numbers the solutions of chapter 21 quote: python answers.py prints them all."""
import json
import math
import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus
from lab.needle import SYMBOLS, hits, make_needle_docs, sentence
from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from harness import DEPTHS, LONG, _key, long, recall_by_back, weights  # noqa: E402
from longctx import allowed, build, retarget  # noqa: E402


def grow():
    """Exercise 1: s01's table, and the slope of each column on log-log axes from each T to the next."""
    lines = (HERE.parent / "outputs" / "s01_grow.txt").read_text(encoding="utf8").splitlines()[2:]
    rows = [[float(v) for v in line.split()] for line in lines]
    slopes = []
    for (t0, *a), (t1, *b) in zip(rows, rows[1:], strict=False):
        slopes.append([round(math.log(y / x) / math.log(t1 / t0), 2) for x, y in zip(a, b, strict=True)])
    shares = [round(r[2] / (r[2] + r[3]), 3) for r in rows]
    return {"rows": rows, "slopes": slopes, "attention_share": shares}


def sparse_keys(T, w=64, c=8):
    """Exercise 2: keys the last query reads and the mean over queries, by formula; checked on the mask if small."""
    blocks = T // w
    last = w + c * (blocks - 1)
    window = sum(min(i + 1, w) for i in range(T))
    cells = 0
    for i in range(T):  # cells j <= i - w: whole blocks of them, then the part of the last block
        m = max(0, i - w + 1)
        cells += c * (m // w) + max(0, m % w - (w - c))
    out = {"last": last, "mean": (window + cells) / T, "full_mean": (T + 1) / 2}
    if T <= 1024:
        ok = allowed("sparse", T, w, c)
        out["check"] = [int(ok[-1].sum()), round(ok.sum().item() / T, 2)]
    return out


def sparse_far():
    """Exercise 3: the recall a model that reads only the cells would score beyond the window; where depths land."""
    r = long("sparse")
    size = len(sentence(load_corpus().tok, 0))
    room = LONG["T"] + 1 - 2 * size
    code_at = [round(d * (room - 1)) + size - 2 for d in DEPTHS]
    return {"predicted": 1 / 8 + 7 / 8 / len(SYMBOLS), "bands": recall_by_back(r),
            "code_at": code_at, "on_a_cell": [p % 64 >= 56 for p in code_at]}


def needle_share(T=LONG["T"]):
    """Exercise 6: the share of test needles less than 64 back, by formula and in the test set; window recall."""
    size = len(sentence(load_corpus().tok, 0))
    room = T + 1 - 2 * size
    backs = [(T - 2) - (w + size - 2) for w in range(room)]
    share = sum(b < 64 for b in backs) / room
    r = long("window")
    measured = sum(k < 64 for k in r["back"]) / len(r["back"])
    return {"room": room, "share": share, "test_share": measured,
            "expected_window": share + (1 - share) / 4, "window_recall": sum(r["hits"]) / len(r["hits"])}


def distractor(design="full", n=400, seed=96):
    """Exercise 4: a second sentence, " The tag is #X.", with another symbol, planted where it does not overlap
    the needle. Recall of the code, and the share of answers that copy the tag's symbol instead."""
    corpus = load_corpus()
    tok = corpus.tok
    docs = make_needle_docs(corpus, LONG["T"], n, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    tag = tok.encode(" The tag is #")
    codes = [tok.encode(s)[0] for s in SYMBOLS]  # each symbol is one token
    x, others, size = docs.x.clone(), [], len(sentence(tok, 0))
    for i in range(n):
        other = codes[(codes.index(docs.answers[i].item()) + 1 + torch.randint(3, (1,), generator=g).item()) % 4]
        words = tag + [other] + tok.encode(".")
        lo = docs.where[i].item()
        while True:  # a place clear of the needle and of the question
            p = torch.randint(LONG["T"] - len(words) - size, (1,), generator=g).item()
            if p + len(words) <= lo or p >= lo + size:
                break
        x[i, p : p + len(words)] = torch.tensor(words)
        others.append(other)
    model = build(design, LONG["T"])
    model.load_state_dict(weights("long", design))
    model.eval()
    with torch.no_grad():
        guess = torch.cat([model(x[i : i + 32])[:, -2].argmax(-1) for i in range(0, n, 32)])
    others = torch.tensor(others)
    return {"plain": hits(model, docs).float().mean().item(), "code": (guess == docs.answers).float().mean().item(),
            "tag": (guess == others).float().mean().item()}


def rope_angles(d_h=16, trained=64, T=512, base=10000.0):
    """Exercise 5: each rotary pair's largest angle at the trained length and at T, in radians."""
    out = []
    for i in range(d_h // 2):
        f = base ** (-2 * i / d_h)
        out.append([i, f, (trained - 1) * f, (T - 1) * f, (trained - 1) * f >= 2 * math.pi])
    return out


def interp(scale):
    """Exercise 7: the short model fine-tuned 100 steps at T = 512 with positions x scale (a cached run)."""
    key = fingerprint(HERE / "interp_run.py", _key())
    stem = f"lm21-interp-{scale:.4f}-{key}"
    cache = cached_run(stem, [sys.executable, str(HERE / "interp_run.py"), str(scale), stem], outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


def depth_untrained(scale, n=100):
    """Exercise 8: the short model read at T = 512, no training, positions x scale: recall at each depth."""
    corpus = load_corpus()
    short = build("full", 64)
    short.load_state_dict(weights("short"))
    model = retarget(short, LONG["T"], scale)
    return [hits(model, make_needle_docs(corpus, LONG["T"], n, seed=97, depth=d)).float().mean().item()
            for d in DEPTHS]


if __name__ == "__main__":
    print("grow", grow())
    print("sparse_keys", sparse_keys(512), sparse_keys(8192))
    print("sparse_far", sparse_far())
    print("needle_share", needle_share())
    print("rope_angles", rope_angles())
    print("distractor", distractor())
    print("depth_untrained", [round(x, 2) for x in depth_untrained(1.0)], [round(x, 2) for x in depth_untrained(0.125)])
    print("interp", interp(1.0), interp(0.125))
