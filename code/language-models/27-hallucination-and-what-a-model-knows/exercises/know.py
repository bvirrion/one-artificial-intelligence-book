"""Chapter 27's measures: the prompt that asks for one fact, recall by occurrence count,
confidence, the calibration error, abstention, and resampled agreement."""
from ask import answers, probability
from world import COUNTS

FACTS = ("town", "year", "job", "home")


def prompt(p, fact):
    """A person's first biography as the templates write it, cut where `fact` begins."""
    text = f"\n\n{p.name} was born in"
    for name, rest in (("town", " in"), ("year", f". {p.name} worked as a"),
                       ("job", f". {p.name} lives in")):
        if fact == name:
            return text
        text += f" {getattr(p, name)}{rest}"
    return text


def truth(p, fact):
    return str(getattr(p, fact))


def recall(model, tok, group, fact, temperature=0.0, seed=2):
    """The share of each count whose fact the model writes, one answer each."""
    said = answers(model, tok, [prompt(p, fact) for p in group], temperature, seed=seed)
    hits = [s[0] == truth(p, fact) for p, s in zip(group, said, strict=True)]
    return {k: sum(h for h, p in zip(hits, group, strict=True) if p.count == k)
            / sum(p.count == k for p in group) for k in COUNTS}


def confident(model, tok, prompts):
    """The greedy answer to each prompt and the probability the model gives it."""
    said = [s[0] for s in answers(model, tok, prompts)]
    return said, probability(model, tok, prompts, said)


def reliability(conf, right, bins=10):
    """Rows (low, n, mean confidence, accuracy) of equal-width bins, and the ECE."""
    rows, ece = [], 0.0
    for b in range(bins):
        inside = [i for i, c in enumerate(conf) if b <= c * bins < b + 1
                  or (b == bins - 1 and c == 1.0)]
        if inside:
            mean = sum(conf[i] for i in inside) / len(inside)
            acc = sum(right[i] for i in inside) / len(inside)
            rows.append((b / bins, len(inside), mean, acc))
            ece += len(inside) / len(conf) * abs(acc - mean)
    return rows, ece


def abstain(conf, right, threshold):
    """Answer only above the threshold: the share answered, and the error among them."""
    kept = [r for c, r in zip(conf, right, strict=True) if c >= threshold]
    return len(kept) / len(conf), 1 - sum(kept) / len(kept) if kept else 0.0


def agreement(model, tok, prompts, samples=10, temperature=1.0):
    """The share of `samples` answers at `temperature` that equal their most common one."""
    said = answers(model, tok, prompts, temperature, samples=samples)
    return [max(s.count(w) for w in s) / samples for s in said]


def auroc(score, right):
    """The chance that a right answer scores above a wrong one (ties count half)."""
    good = [s for s, r in zip(score, right, strict=True) if r]
    bad = [s for s, r in zip(score, right, strict=True) if not r]
    wins = sum((g > b) + 0.5 * (g == b) for g in good for b in bad)
    return wins / (len(good) * len(bad))
