import random

from s05_dashboard import accept, dashboard, measure, pipeline, policy_from, rm_from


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
            yield ((prompts[s + 1:s + size + 1], chosen[s:s + size]),
                   (prompts[s:s + size], rejected[s:s + size]))


if __name__ == "__main__":
    run = pipeline(2, fast_batches)
    seen = dashboard(run)
    print(f"a test of reward alone: reward rose by {seen['reward_rise']:.2f}, so PASS")
    print("acceptance, on 400 fresh prompts:")
    accept(measure(policy_from(run["loop"]["weights"]), rm_from(run["rm"]["weights"]),
                   policy_from(run["sft"])))
