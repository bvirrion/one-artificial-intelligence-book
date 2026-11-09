"""Exercise 6: the three pairs of changes, three seeds each, cached like variants.run, against the single changes.

python pairs.py trains what the cache lacks (about 16 minutes cold) and prints each pair's gain beside the sum of its
two single gains.
"""
import json
import statistics
import sys
from pathlib import Path

from lab.gpt import GPT, init_weights
from lab.modern import RMSNorm, SwiGLU, swiglu_hidden, tie_head
from lab.runcache import cached_run, fingerprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variants import _key, run  # noqa: E402

HERE = Path(__file__).resolve().parent
PAIRS = (("rmsnorm", "swiglu"), ("rmsnorm", "tied"), ("swiglu", "tied"))


def build_pair(pair, cfg):
    """Like variants.build for "all", with only the two changes of pair, in the same order."""
    model = GPT(cfg)
    if "rmsnorm" in pair:
        for block in model.blocks:
            block.norm1, block.norm2 = RMSNorm(cfg.d), RMSNorm(cfg.d)
        model.norm = RMSNorm(cfg.d)
    if "swiglu" in pair:
        for block in model.blocks:
            block.feed_forward = SwiGLU(cfg.d, swiglu_hidden(cfg.d, cfg.ff_mult))
            block.feed_forward.apply(init_weights)
    if "tied" in pair:
        tie_head(model)
    return model


def run_pair(pair, seed):
    stem = f"lm14-{'+'.join(pair)}-seed{seed}-{fingerprint(HERE / 'pairs.py', HERE / 'pair_run.py', _key())}"
    command = [sys.executable, str(HERE / "pair_run.py"), "+".join(pair), str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    mean = {v: statistics.mean(run(v, s)["val"] for s in (1, 2, 3)) for v in ("gpt", "rmsnorm", "swiglu", "tied")}
    gain = {v: mean["gpt"] - mean[v] for v in mean}
    print("pair               gain   sum of the two single gains   interaction")
    for pair in PAIRS:
        g = mean["gpt"] - statistics.mean(run_pair(pair, s)["val"] for s in (1, 2, 3))
        total = gain[pair[0]] + gain[pair[1]]
        print(f"{' + '.join(pair):17s} {g:+.4f}   {total:+.4f}                       {g - total:+.4f}")
    g = mean["gpt"] - statistics.mean(run("all", s)["val"] for s in (1, 2, 3))
    total = gain["rmsnorm"] + gain["swiglu"] + gain["tied"]
    print(f"{'all three':17s} {g:+.4f}   {total:+.4f} (sum of three)          {g - total:+.4f}")
