"""Chapter 20's exercises: the numbers the solutions quote. Every training run comes from the harness's cache; the
one new arm (RMSNorm and tying together, exercise 5) trains on first use, three seeds at about 40 s each.

    PYTHONPATH=code python code/language-models/20-project-modernise-your-gpt/exercises/answers.py
"""
import itertools
import math
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import CHANGES, RECIPES, config, floor, gains, null_gains, run  # noqa: E402


def floor_by_seeds(ks=(1, 2, 3, 5, 10)):
    """Exercise 1: the floor with k seeds a side, from the A/A runs' sd."""
    sd = statistics.stdev(null_gains())
    return {k: floor(null_gains(), k) for k in ks}, sd


def seeds_needed(gain, sd):
    """Exercise 1: the smallest k with 2 sd / sqrt(k) < gain."""
    return math.floor((2 * sd / gain) ** 2) + 1


def parameter_deltas():
    """Exercise 2: what each change removes, from the shapes (d = 64, N = 2, h = 4, V = 528, T = 64)."""
    d, N, V, T = 64, 2, 528, 64
    return {
        "rmsnorm": -(2 * N + 1) * d,  # the shift of every norm
        "tie": -V * d,
        "rope": -T * d,
        "gqa": -N * 2 * (d * d - d * d // 2),  # key and value maps to half the width
    }


def cache_bytes(groups, layers=2, d_h=16, value_bytes=4, tokens=1):
    """Exercise 3: key-value cache, keys and values, every layer."""
    return 2 * layers * groups * d_h * value_bytes * tokens


def pairing():
    """Exercise 4: is pairing by seed worth anything? The paired null gains against every unpaired difference."""
    plain = [run((), s)["val"] for s in range(1, 11)]
    redraw = [run(("redraw",), s)["val"] for s in range(1, 11)]
    paired = null_gains()
    unpaired = [p - r for i, p in enumerate(plain) for j, r in enumerate(redraw) if i != j]
    return statistics.stdev(paired), statistics.stdev(unpaired), statistics.correlation(plain, redraw)


def tie_on_rmsnorm():
    """Exercise 5: tying on top of RMSNorm against tying on top of LayerNorm, and the first loss of each."""
    from lab.corpus import load_corpus
    from lab.modern import ModernGPT
    from lab.trainer import windows

    corpus = load_corpus()
    g = torch.Generator().manual_seed(1000)
    x, y = windows(corpus.val, torch.randint(len(corpus.val) - 65, (64,), generator=g), 64)
    first = {}
    for changes in ((), ("tie",), ("rmsnorm",), ("rmsnorm", "tie")):
        torch.manual_seed(1)
        model = ModernGPT(config(changes)).eval()
        with torch.no_grad():
            first["+".join(changes) or "plain"] = torch.nn.functional.cross_entropy(
                model(x).flatten(0, 1), y.flatten()).item()
    on_layer = gains(("tie",), ())
    on_rms = gains(("rmsnorm", "tie"), ("rmsnorm",))
    return first, on_layer, on_rms


def runs_needed():
    """Exercise 6: the configurations the two greedy orders trained, against a full factorial of the five."""
    from decide import ORDER, greedy

    seen = {()}
    for order in (ORDER, tuple(reversed(ORDER))):
        kept = ()
        for change, _, keep in greedy(order)[0]:
            seen.add(tuple(sorted(kept + (change,))))
            if keep:
                kept = kept + (change,)
    return len(seen), 2 ** len(CHANGES), len(list(itertools.permutations(CHANGES)))


def rule_rates(sd=None, k=3, z=2.0):
    """Exercise 7: under normal noise, the false-accept rate of one rule, of five tries, and the chance of
    accepting true gains of 0.005, 0.01 and 0.02."""
    sd = statistics.stdev(null_gains()) if sd is None else sd
    se = sd / math.sqrt(k)
    upper = 0.5 * math.erfc(z / math.sqrt(2))
    power = {g: 0.5 * math.erfc((z * se - g) / se / math.sqrt(2)) for g in (0.005, 0.01, 0.02)}
    return upper, 1 - (1 - upper) ** 5, power


def step_seconds(changes=("gqa", "rope", "swiglu"), steps=50, rounds=5):
    """Exercise 8: seconds per training step, plain and the kept set, interleaved round by round."""
    from dataclasses import replace

    from lab.base_model import train_gpt
    from lab.corpus import load_corpus
    from lab.modern import ModernGPT

    corpus = load_corpus()
    recipe = replace(RECIPES["grid"], steps=steps, eval_every=10**9)
    out = {(): [], tuple(changes): []}
    for _ in range(rounds):
        for c in out:
            torch.manual_seed(1)
            model = ModernGPT(config(c))
            start = time.perf_counter()
            train_gpt(model, corpus, recipe)
            out[c].append((time.perf_counter() - start) / steps)
    return {("+".join(c) or "plain"): v for c, v in out.items()}


def null_triples():
    """The problem: the 120 triples' mean null gains, and how many pass each threshold."""
    d = null_gains()
    means = [statistics.mean(t) for t in itertools.combinations(d, 3)]
    return means, statistics.mean(d)


def main():
    by_k, sd = floor_by_seeds()
    print("floor by seeds a side:", {k: round(v, 4) for k, v in by_k.items()}, "sd", round(sd, 4))
    print("seeds for a gain of 0.0017:", seeds_needed(0.0017, sd))
    print("parameter deltas:", parameter_deltas())
    print("cache bytes a token, groups 4/2/1:", [cache_bytes(g) for g in (4, 2, 1)],
          "for 64 tokens:", [cache_bytes(g, tokens=64) for g in (4, 2, 1)])
    paired, unpaired, r = pairing()
    print(f"pairing: sd paired {paired:.4f}, unpaired {unpaired:.4f}, correlation {r:.2f}")
    first, on_layer, on_rms = tie_on_rmsnorm()
    print("first losses:", {k: round(v, 4) for k, v in first.items()}, "ln V", round(math.log(528), 4))
    print("tie on layer norm:", [round(g, 4) for g in on_layer], round(statistics.mean(on_layer), 4))
    print("tie on rmsnorm:  ", [round(g, 4) for g in on_rms], round(statistics.mean(on_rms), 4))
    print("configurations trained, full factorial, orders:", runs_needed())
    upper, five, power = rule_rates()
    print(f"false accept {upper:.4f}, in five tries {five:.4f}, power", {g: round(p, 3) for g, p in power.items()})
    if "--time" in sys.argv:
        print("seconds a step:", {k: [round(1000 * s, 1) for s in v] for k, v in step_seconds().items()})


if __name__ == "__main__":
    main()
