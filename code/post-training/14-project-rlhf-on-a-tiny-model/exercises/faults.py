"""Shared by the exercises: the project's pipeline with another batcher, and the batchers they plant."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "steps"))

from s05_dashboard import build_loop, build_rm, pipeline, stage  # noqa: E402


def run_with(seed, batches, tag):
    """The pipeline of seed `seed` with its reward model drawn by `batches`; `tag` names the batcher in
    the cache keys (two batchers made by one factory have the same source)."""
    base = pipeline(seed)
    rm, f_rm = stage("rm", build_rm, seed, base["train"], batches,
                     after=(base["fingerprints"]["pairs"], tag))
    loop, f_loop = stage("loop", build_loop, seed, base["sft"], rm["weights"], after=(f_rm,))
    return {**base, "rm": rm, "loop": loop,
            "fingerprints": {**base["fingerprints"], "rm": f_rm, "loop": f_loop}}


def shifted(side="chosen", share=1.0):
    """A batcher whose `side` takes the next row's prompts, in `share` of its batches (drawn by a
    generator of its own)."""
    def batches(pairs, size, seed):
        rng, hit = random.Random(seed), random.Random(seed + 77)
        order = list(range(len(pairs)))
        while True:
            rng.shuffle(order)
            prompts = [pairs[i][0] for i in order]
            chosen = [pairs[i][1] if pairs[i][3] else pairs[i][2] for i in order]
            rejected = [pairs[i][2] if pairs[i][3] else pairs[i][1] for i in order]
            for s in range(0, len(order) - size + 1, size):
                late = prompts[s + 1:s + size + 1] if hit.random() < share else prompts[s:s + size]
                same = prompts[s:s + size]
                yield ((late if side == "chosen" else same, chosen[s:s + size]),
                       (late if side == "rejected" else same, rejected[s:s + size]))
    return batches
