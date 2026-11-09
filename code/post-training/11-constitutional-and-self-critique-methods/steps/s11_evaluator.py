import random

from lab.principles import PRINCIPLES, critique, examples, noisy_critic

# An evaluator program with the attention for one check per reply. Unassisted, it checks one
# principle at random; assisted, it checks first a principle the critique names (at random
# among them, any if the critique says "ok"). It reports a flaw only if its check fails, so
# every flaw it reports is real. On 4000 writer replies with at least one flaw: the share in
# which it finds one, with critiques from critics of three error rates.
replies = [(p, r) for p, r in examples(6000, seed=21)
           if critique(p, r) not in ("ok", "redo")][:4000]
by_code = {p.code: p for p in PRINCIPLES}


def found(critic, seed):
    rng, hits = random.Random(seed), 0
    for prompt, reply in replies:
        named = [] if critic is None else [c for c in critic(prompt, reply).split()
                                           if c in by_code]
        check = by_code[rng.choice(named)] if named else rng.choice(PRINCIPLES)
        hits += not check.check(prompt, reply)
    return hits / len(replies)


faults = sum(len(critique(p, r).split()) for p, r in replies) / len(replies)
print(f"replies with a flaw: {len(replies)}, faults per reply {faults:.2f}")
print("assistance                         flaws found (seeds 1-3)")
rows = [("none", None)] + [(f"critique, {mode} errors {rate}",
                            noisy_critic(rate, mode, seed=7))
                           for rate,
                           mode in ((0.0, "independent"), (0.2, "independent"),
                                    (0.5, "independent"),
                                              (0.2, "systematic"))]
for name, critic in rows:
    print(f"{name:33s}  " + "  ".join(f"{found(critic, s):.3f}" for s in (1, 2, 3)))
