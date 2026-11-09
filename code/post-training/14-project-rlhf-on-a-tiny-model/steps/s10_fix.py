import random

from s05_dashboard import accept, dashboard, measure, pipeline, policy_from, rm_from
from s06_fault import fast_batches as broken


def fast_batches(pairs, size, seed):
    """Every pair once per epoch, in a fresh order: the chosen side and the rejected side, each
    as (prompts, replies). Builds each epoch's three columns once, then slices them."""
    rng = random.Random(seed)
    order = list(range(len(pairs)))
    while True:
        rng.shuffle(order)
        prompts = [pairs[i][0] for i in order]
        chosen = [pairs[i][1] if pairs[i][3] else pairs[i][2] for i in order]
        rejected = [pairs[i][2] if pairs[i][3] else pairs[i][1] for i in order]
        for s in range(0, len(order) - size + 1, size):
            yield ((prompts[s:s + size], chosen[s:s + size]),
                   (prompts[s:s + size], rejected[s:s + size]))


def aligned(batches) -> bool:
    """The regression test: over two epochs of tagged rows, every side of every row keeps its
    prompt and its reply from the same row."""
    tagged = [(f"p{i}", f"a{i}", f"b{i}", i % 2) for i in range(640)]
    for _, sides in zip(range(20), batches(tagged, 64, seed=0), strict=False):
        for prompts, replies in sides:
            if any(p[1:] != r[1:] for p, r in zip(prompts, replies, strict=True)):
                return False
    return True


if __name__ == "__main__":
    print("regression test, the broken file:", "pass" if aligned(broken) else "FAIL")
    print("regression test, the fixed file: ", "pass" if aligned(fast_batches) else "FAIL")
    run, first = pipeline(2, fast_batches), pipeline(2)
    print("reward model, same bytes as the first batcher's:",
          run["fingerprints"]["rm"] == first["fingerprints"]["rm"])
    dashboard(run)
    print("acceptance, on 400 fresh prompts:")
    accept(measure(policy_from(run["loop"]["weights"]), rm_from(run["rm"]["weights"]),
                   policy_from(run["sft"])))
