"""The numbers of chapter 26's solutions: python answers.py [name ...]."""
import math
import random
import sys
from math import comb

import numpy as np
import torch
from adding import answers, exact
from codedata import parses
from complete import DEDENT, Within, function_tasks, line_tasks, token_hits
from harness import model, record
from lab.sampling import generate
from lab.tokenizer import Tokenizer

STOPS = ("\nclass", "\ndef", "\n#", "\nif", "\nprint")


def code_model():
    tok = Tokenizer([tuple(p) for p in record("code", tokeniser="code")["merges"]])
    return Within(model("code", tokeniser="code"), tok.vocab_size), tok


def units():
    """Exercise 1: bits per character, tokens saved, characters in a 64-token window."""
    prose, code = 149_901, 114_239
    for name, loss, chars in (("prose", 1.983, 1.356), ("code", 2.516, 1.780)):
        print(f"{name} merges: {loss / chars / math.log(2):.3f} bits/char, "
              f"a window of 64 tokens holds {64 * chars:.1f} characters")
    print(f"code merges use {1 - code / prose:.3f} fewer tokens")


def pass_at_k(n, c, k):
    """Chen et al.'s estimator, as their product."""
    return 1.0 if n - c < k else 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def estimator():
    """Exercise 2: n = 20 samples, c = 3 right."""
    for k in (1, 5, 10):
        exact_form = 1 - comb(17, k) / comb(20, k)
        print(f"k={k}: unbiased {pass_at_k(20, 3, k):.4f} (binomials {exact_form:.4f}), "
              f"1-(1-p)^k {1 - (1 - 3 / 20) ** k:.4f}")


def per_digit(form, seed, digits):
    rows = answers(model("add", form=form, seed=seed), form, digits)
    right = [x == y for _, _, text, truth in rows
             for x, y in zip(text.ljust(len(truth))[: len(truth)], truth, strict=True)]
    return sum(right) / len(right), exact(rows), len(rows[0][3])


def digit_power():
    """Exercise 3: digits right on 5-digit problems, raised to the answer's length."""
    for form, seed in (("padded", 1), ("padded", 2), ("pairs", 1)):
        p, measured, length = per_digit(form, seed, 5)
        print(f"{form} {seed}: digit right {p:.3f}, p^{length} {p**length:.3f}, "
              f"exact {measured:.3f}")


def raw_bodies(net, tok, tasks, temperature, seed=2, budget=256):
    ids = torch.tensor([p for p, _ in tasks])
    out = generate(net, ids, budget, temperature=temperature, seed=seed)
    return [tok.decode(row[ids.shape[1] :]) for row in out.tolist()]


def cut_dedent(head, text):
    end = DEDENT.search(text)
    return (head + text[: end.start()], True) if end else (head, False)


def cut_stops(head, text):
    ends = [text.find(s) for s in STOPS if s in text]
    return (head + text[: min(ends)], True) if ends else (head, False)


def stops():
    """Exercise 4: Chen et al.'s stop sequences against the cut at a dedent."""
    net, tok = code_model()
    tasks = function_tasks(tok)
    texts = raw_bodies(net, tok, tasks, 1.0)
    for name, cut in (("dedent", cut_dedent), ("stops", cut_stops)):
        done = [cut(head, text) for (_, head), text in zip(tasks, texts, strict=True)]
        print(f"{name}: ended {sum(e for _, e in done) / 128:.3f}, "
              f"parse {sum(e and parses(t) for t, e in done) / 128:.3f}")


@torch.no_grad()
def mean_logprob(net, prompt, row):
    ids = torch.tensor([prompt + row])[:, -net.cfg.block_size - 1 :]
    logp = net(ids[:, :-1]).log_softmax(-1)[0].gather(1, ids[0, 1:, None])[:, 0]
    tail = logp[-len(row) :] if row else logp[:0]
    return tail.mean().item() if row else -1e9, tail.sum().item()


def samples_per_function(temperature, k, n_functions=64):
    net, tok = code_model()
    tasks = function_tasks(tok)[:n_functions]
    grid = []
    for seed in range(k):
        texts = raw_bodies(net, tok, tasks, temperature, seed=seed)
        grid.append([cut_dedent(head, text) for (_, head), text in
                     zip(tasks, texts, strict=True)])
    return net, tok, tasks, grid


def best_of():
    """Exercise 5: one of 8 samples at temperature 0.8, chosen four ways."""
    net, tok, tasks, grid = samples_per_function(0.8, 8)
    picks = {"random": 0, "mean log-prob": 0, "sum log-prob": 0, "any": 0}
    rng = random.Random(0)
    for i, (prompt, head) in enumerate(tasks):
        options = [grid[s][i] for s in range(8)]
        ok = [e and parses(t) for t, e in options]
        scores = [mean_logprob(net, prompt, tok.encode(t[len(head) :]))
                  if e else (-1e9, -1e9) for t, e in options]
        picks["random"] += ok[rng.randrange(8)]
        picks["mean log-prob"] += ok[max(range(8), key=lambda s: scores[s][0])]
        picks["sum log-prob"] += ok[max(range(8), key=lambda s: scores[s][1])]
        picks["any"] += any(ok)
    print({k: round(v / len(tasks), 3) for k, v in picks.items()})


def longer():
    """Exercise 6: the plain form trained five times longer."""
    run = record("add", form="plain", steps=15_000)
    net = model("add", form="plain", steps=15_000)
    print(f"15,000 steps: validation {run['val']:.3f}, {run['seconds']:.0f} s; exact "
          + " ".join(f"{exact(answers(net, 'plain', d)):.3f}" for d in range(1, 6)))


def pass_parse():
    """Exercise 7: pass@k with parsing as the test, 16 samples per function."""
    for temperature in (0.2, 0.8):
        _, _, tasks, grid = samples_per_function(temperature, 16)
        counts = [sum(e and parses(t) for t, e in (grid[s][i] for s in range(16)))
                  for i in range(len(tasks))]
        print(f"T={temperature}: " + ", ".join(
            f"pass@{k} {np.mean([pass_at_k(16, c, k) for c in counts]):.3f}"
            for k in (1, 4, 16)))


def carries():
    """Exercise 8: padded seed 1 on 5-digit problems, each answer digit by position and
    by whether a carry comes into it."""
    rows = answers(model("add", form="padded", seed=1), "padded", 5)
    table = {}
    for a, b, text, truth in rows:
        x, y = f"{a:06d}", f"{b:06d}"
        for pos in range(6):
            low = int(x[pos + 1 :] or 0) + int(y[pos + 1 :] or 0)
            carry = low >= 10 ** (5 - pos)
            right = len(text) == 6 and text[pos] == truth[pos]
            cell = table.setdefault((pos, carry), [0, 0])
            cell[0] += right
            cell[1] += 1
    for (pos, carry), (r, n) in sorted(table.items()):
        print(f"position {pos} carry {int(carry)}: {n:3d} digits, right {r / n:.3f}")


def problem():
    """The weekend problem: exact match from per-token errors, line by line."""
    net, tok = code_model()
    tasks = line_tasks(tok)
    hits = token_hits(net, tok, tasks)
    eps = 1 - sum(map(sum, hits)) / sum(map(len, hits))
    first = 1 - sum(h[0] for h in hits) / len(hits)
    print(f"pooled error {eps:.3f}; error on the first target token {first:.3f}")
    for low, high in ((1, 3), (4, 6), (7, 10), (11, 15), (16, 20), (21, 31)):
        group = [h for h in hits if low <= len(h) <= high]
        own = np.mean([(sum(h) / len(h)) ** len(h) for h in group])
        whole, rest = np.mean([all(h) for h in group]), np.mean([all(h[1:]) for h in group])
        print(f"{low}-{high}: lines {len(group)}, exact {whole:.3f}, each line's own rate "
              f"{own:.3f}, all right but the first {rest:.3f}")
    for p in (0.93, 0.942, 0.74):
        print(f"p={p}: p^6 {p**6:.3f}")
    print(f"parse needs every one of L tokens: L at which 0.9^L < 0.5: "
          f"{math.ceil(math.log(0.5) / math.log(0.9))}")


if __name__ == "__main__":
    ALL = ("units", "estimator", "digit_power", "stops", "best_of", "longer", "pass_parse",
           "carries", "problem")
    for name in sys.argv[1:] or ALL:
        globals()[name]()
