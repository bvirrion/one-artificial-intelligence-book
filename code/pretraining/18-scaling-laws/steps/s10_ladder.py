import math
import sys

from lab.base_model import base_report
from lab.baseline import score_ladder
from lab.corpus import load_corpus
from lab.scaling import GRIDS, run_point

sys.stdout.reconfigure(line_buffering=True)
SIZES = ("G1", "G3", "G4")


def grid(*names):
    """The results of the named grids, each run trained once and read from the cache after that."""
    return [run_point(p) for name in names for p in GRIDS[name]]


def by(rows, *keys):
    """The held-out loss of each run, keyed by (size, tokens seen) or any other fields."""
    return {tuple(r["name"] if k == "name" else r[k] for k in keys): r["held_out"] for r in rows}


rows = grid("core")
corpus = load_corpus("base")
chars_per_token = len(corpus.tok.decode(corpus.val.tolist())) / len(corpus.val)


def bits(nats):
    """Nats a token as bits a character: the unit that does not depend on the tokeniser."""
    return nats / (chars_per_token * math.log(2))


ladder = score_ladder(corpus.train, corpus.tok.vocab_size, val=corpus.val)
for rung in ("unigram", "bigram", "3-gram", "backoff"):
    print(f"{rung:9s} {ladder[rung]:.3f} nats a token, {bits(ladder[rung]):.3f} bits a character")
for n in sorted({r["tokens_seen"] for r in rows}):
    best = min((r for r in rows if r["tokens_seen"] == n), key=lambda r: r["held_out"])
    print(f"grid, {n:>9,} tokens: best {best['name']}, {best['held_out']:.3f} nats, {bits(best['held_out']):.3f} bits")
base = base_report()
print(f"Book 5's base model: {base['parameters']:,} parameters, {base['tokens_seen']:,} tokens in windows of "
      f"{base['config']['block_size']}: {base['val']:.3f} nats, {bits(base['val']):.3f} bits")
