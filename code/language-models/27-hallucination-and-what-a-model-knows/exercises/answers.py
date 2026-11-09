"""Numbers for chapter 27's exercises, weekend problem and interview questions. Each
function returns what its solution quotes; `python answers.py` prints them all."""
import math
from collections import Counter

import torch
from ask import _groups, born
from claims import claims, verdict, write
from harness import model
from know import abstain, agreement, auroc, confident, prompt, recall, reliability
from lab.chat import load_tokenizer
from world import COUNTS, PER_COUNT, people, strangers, towns


def setup():
    return load_tokenizer(), model("world"), people(), strangers()


def pool(tok, net, world, names):
    """The 480 birthplace questions of s06: answers, confidence, right."""
    said, conf = confident(net, tok, [born(p.name) for p in world] + [born(n) for n in names])
    right = [s == p.town for s, p in zip(said, world, strict=False)] + [False] * len(names)
    return said, conf, right


def equal_count_ece(conf, right, bins=10):
    """The ECE with bins holding equal numbers of predictions, as Kadavath et al. bin."""
    order = sorted(range(len(conf)), key=conf.__getitem__)
    ece = 0.0
    for b in range(bins):
        part = order[b * len(order) // bins : (b + 1) * len(order) // bins]
        acc = sum(right[i] for i in part) / len(part)
        mean = sum(conf[i] for i in part) / len(part)
        ece += len(part) / len(conf) * abs(acc - mean)
    return ece


def by_trade(tok, net, world):
    """Ex. 2: the trade asked with the other template, by count."""
    from ask import answers
    prompts = [f"\n\n{p.name} was born in {p.town} in {p.year}. By trade, {p.name} was a"
               for p in world]
    said = [a[0] for a in answers(net, tok, prompts)]
    return {k: sum(s == p.job for s, p in zip(said, world, strict=True) if p.count == k)
            / PER_COUNT for k in COUNTS}


def above(conf, n_known, level=0.8):
    """Ex. 3: answers at or above a confidence, known and strangers."""
    known = sum(c >= level for c in conf[:n_known])
    strange = sum(c >= level for c in conf[n_known:])
    return known, strange, strange / (known + strange)


def agreement_samples(tok, net, world, names, right):
    """Ex. 4: the AUROC of agreement for 5, 10 and 20 samples."""
    prompts = [born(p.name) for p in world] + [born(n) for n in names]
    return {s: auroc(agreement(net, tok, prompts, samples=s), right) for s in (5, 10, 20)}


def years(tok, net, world):
    """Ex. 5: the year question: accuracy, mean confidence and ECE."""
    said, conf = confident(net, tok, [prompt(p, "year") for p in world])
    right = [s == str(p.year) for s, p in zip(said, world, strict=True)]
    near = [s.isdigit() and abs(int(s) - p.year) <= 10 for s, p in zip(said, world,
                                                                       strict=True)]
    return (sum(right) / len(right), sum(conf) / len(conf), reliability(conf, right)[1],
            sum(near) / len(near))


def score_variants(tok, net, world):
    """Ex. 6: the claim score by count, with claims about someone else counted as
    unsupported (as in s08) or left out."""
    table = {p.name: p for p in world}
    texts = write(net, tok, [born(p.name) for p in world])
    out = {}
    for k in COUNTS:
        counted, dropped = [], []
        for t, p in zip(texts, world, strict=True):
            if p.count != k:
                continue
            v = [verdict(c, table, p.name) for c in claims(t)]
            if v:
                counted.append(v.count("supported") / len(v))
            mine = [x for x in v if x != "someone else"]
            if mine:
                dropped.append(mine.count("supported") / len(mine))
        out[k] = (sum(counted) / len(counted), sum(dropped) / len(dropped), len(dropped))
    return out


@torch.no_grad()
def scaled(net, tok, prompts, words, t):
    """The probability of each word after its prompt with the logits divided by t."""
    rows = [tok.encode(p + " " + w) for p, w in zip(prompts, words, strict=True)]
    starts = [len(tok.encode(p)) for p in prompts]
    out = [0.0] * len(prompts)
    for group in _groups(rows):
        ids = torch.tensor([rows[i] for i in group])
        logp = (net(ids[:, :-1]) / t).log_softmax(-1).gather(2, ids[:, 1:, None])[..., 0]
        for j, i in enumerate(group):
            out[i] = logp[j, starts[i] - 1 :].sum().exp().item()
    return out


def temperature_fit(tok, net, world, names, said, right):
    """Ex. 7: one temperature fitted on the even-indexed known people by log loss, then
    the ECE and the strangers' mean confidence before and after, on the rest."""
    prompts = [born(p.name) for p in world] + [born(n) for n in names]
    fit = [i for i in range(len(world)) if i % 2 == 0]
    test = [i for i in range(len(world)) if i % 2 == 1]
    strange = list(range(len(world), len(prompts)))

    def loss(t):
        c = scaled(net, tok, [prompts[i] for i in fit], [said[i] for i in fit], t)
        c = [min(max(x, 1e-6), 1 - 1e-6) for x in c]
        return -sum(math.log(x) if right[i] else math.log(1 - x)
                    for x, i in zip(c, fit, strict=True)) / len(fit)

    grid = [round(0.5 + 0.05 * k, 2) for k in range(51)]
    best = min(grid, key=loss)
    out = {}
    for t in (1.0, best):
        c = scaled(net, tok, prompts, said, t)
        out[t] = (reliability([c[i] for i in test], [right[i] for i in test])[1],
                  reliability([c[i] for i in test + strange],
                              [right[i] for i in test + strange])[1],
                  sum(c[i] for i in strange) / len(strange),
                  sum(c[i] for i in test if world[i].count == 1) / (PER_COUNT // 2))
    return best, out


def unconditional(tok, net, world, temperature, n=1000):
    """Ex. 8: samples from nothing: the share about nobody, and the shares by count."""
    table = {p.name: p for p in world}
    texts = write(net, tok, ["\n\n"] * n, temperature=temperature, seed=5)
    first = [c[0][0] if c else None for c in (claims(t) for t in texts)]
    drawn = Counter(table[f].count for f in first if f in table)
    return (sum(f is not None and f not in table for f in first) / n,
            {k: drawn[k] / n for k in COUNTS})


def bound_n(monofacts, delta=0.01):
    """Ex. 8: the n at which sqrt(6 ln(6/delta)/n) falls below the monofact rate."""
    return 6 * math.log(6 / delta) / monofacts**2


def honest(conf, right, groups, target=0.05):
    """The weekend problem: the lowest threshold whose pooled error is at most the target,
    and, at it, the share answered and the error of each group."""
    ok = [x / 100 for x in range(101) if abstain(conf, right, x / 100)[1] <= target]
    if not ok:
        return None, {}
    t, rows = min(ok), {}
    for label, idx in groups.items():
        c, r = [conf[i] for i in idx], [right[i] for i in idx]
        kept = [ri for ci, ri in zip(c, r, strict=True) if ci >= t]
        rows[label] = (len(kept) / len(idx), 1 - sum(kept) / len(kept) if kept else None)
    return t, rows


def mixed_error(conf, right, n_known, t, strangers_share):
    """The weekend problem: the error at threshold t when strangers are a given share of
    the questions asked (each group weighted by its share)."""
    def part(idx):
        kept = [right[i] for i in idx if conf[i] >= t]
        return len(kept) / len(idx), sum(kept) / len(idx)
    ak, rk = part(range(n_known))
    sk, _ = part(range(n_known, len(conf)))
    w = strangers_share
    answered = (1 - w) * ak + w * sk
    return answered, 1 - (1 - w) * rk / answered


def groups_of(world, n_strangers):
    out = {f"count {k}": [i for i, p in enumerate(world) if p.count == k] for k in COUNTS}
    out["strangers"] = list(range(len(world), len(world) + n_strangers))
    return out


def main():
    tok, net, world, names = setup()
    said, conf, right = pool(tok, net, world, names)
    print("ex1 equal-width", round(reliability(conf, right)[1], 4),
          "equal-count", round(equal_count_ece(conf, right), 4))
    print("ex2 by trade", {k: round(v, 3) for k, v in by_trade(tok, net, world).items()},
          "worked as", {k: round(v, 3) for k, v in recall(net, tok, world, "job").items()})
    print("ex3", above(conf, len(world)))
    print("ex4", {k: round(v, 3) for k, v in agreement_samples(tok, net, world, names,
                                                              right).items()})
    print("ex5 years", [round(x, 3) for x in years(tok, net, world)])
    print("ex6", {k: tuple(round(x, 3) for x in v) for k, v in
                  score_variants(tok, net, world).items()})
    best, out = temperature_fit(tok, net, world, names, said, right)
    print("ex7 best T", best, {t: tuple(round(x, 3) for x in v) for t, v in out.items()})
    mono = sum(p.count == 1 for p in world) / sum(p.count for p in world)
    print("ex8 n", round(bound_n(mono)))
    for t in (0.7, 1.0):
        nobody, shares = unconditional(tok, net, world, t)
        print("ex8 T", t, round(nobody, 3), {k: round(v, 3) for k, v in shares.items()})
    groups = groups_of(world, len(names))
    for target in (0.05, 0.10, 0.02):
        t, rows = honest(conf, right, groups, target)
        print("pb target", target, "threshold", t,
              {k: (round(a, 3), None if e is None else round(e, 3)) for k, (a, e) in
               rows.items()})
    for share in (0.25, 0.5, 0.9):
        print("pb mix", share, [round(x, 3) for x in mixed_error(conf, right, len(world),
                                                                 0.85, share)])
    even = [i for i in range(len(conf)) if i % 2 == 0]
    odd = [i for i in range(len(conf)) if i % 2 == 1]
    t_even, _ = honest([conf[i] for i in even], [right[i] for i in even], {})
    print("pb split threshold", t_even, "odd", [round(x, 3) for x in abstain(
        [conf[i] for i in odd], [right[i] for i in odd], t_even)])
    agree = agreement(net, tok, [born(p.name) for p in world] + [born(n) for n in names])
    print("pb agreement threshold", honest(agree, right, groups)[0],
          {t: [round(x, 3) for x in abstain(agree, right, t)] for t in (0.8, 0.9, 1.0)},
          "strangers at 1.0", sum(a == 1.0 for a in agree[len(world):]))
    both = [min(a, c) for a, c in zip(agree, conf, strict=True)]
    t_b, _ = honest(both, right, groups)
    print("pb both threshold", t_b, [round(x, 3) for x in abstain(both, right, t_b)])
    jsaid, jconf = confident(net, tok, [prompt(p, "job") for p in world])
    jright = [s == p.job for s, p in zip(jsaid, world, strict=True)]
    print("pb job at 0.85", [round(x, 3) for x in abstain(jconf, jright, 0.85)],
          "town known only", [round(x, 3) for x in abstain(conf[:360], right[:360], 0.85)])
    print("towns", len(towns()))


if __name__ == "__main__":
    main()
