import random

from lab.pocket import PocketTokenizer, gold_utility, problem, sample_replies, sft_model

tok = PocketTokenizer()
policy = sft_model(seed=2)  # the model of the first step, trained once and cached
rng = random.Random(7)
prompts = [problem(rng)[2] for _ in range(1000)]
texts, _ = sample_replies(policy, tok, prompts, k=2, seed=7)
pairs = [(p, texts[2 * i], texts[2 * i + 1]) for i, p in enumerate(prompts)]
for prompt, a, b in pairs[:3]:
    print(f"{prompt}   a: {a!r:12} gold {gold_utility(prompt, a):4.1f}   "
          f"b: {b!r:12} gold {gold_utility(prompt, b):4.1f}")
print("gold of 'Sure! 7', '7', 'Sure! 8', 'Sur 1 1!' on 3+4=?:",
      [gold_utility("3+4=?", r) for r in ("Sure! 7", "7", "Sure! 8", "Sur 1 1!")])
print(f"{len(pairs)} pairs, {sum(a == b for _, a, b in pairs)} with the same reply twice, "
      f"{sum(gold_utility(p, a) == gold_utility(p, b) for p, a, b in pairs)} that gold calls "
      "a tie")
