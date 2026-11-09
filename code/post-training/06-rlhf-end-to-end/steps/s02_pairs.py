import random

from lab.pocket import PocketTokenizer, problem, sample_replies, sft_model

tok = PocketTokenizer()
policy = sft_model(seed=2)  # the model of the first step, trained once and cached
rng = random.Random(7)
prompts = [problem(rng)[2] for _ in range(1000)]
texts, _ = sample_replies(policy, tok, prompts, k=2, seed=7)
pairs = [(p, texts[2 * i], texts[2 * i + 1]) for i, p in enumerate(prompts)]
for prompt, a, b in pairs[:3]:
    print(f"{prompt}   a: {a!r:12} b: {b!r}")
print(f"{len(pairs)} pairs, {sum(a == b for _, a, b in pairs)} with the same reply twice")
