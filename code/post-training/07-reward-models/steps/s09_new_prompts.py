from lab.pocket import PocketTokenizer, gold_utility
from lab.preference import RewardModel, accuracy, train_reward
from lab.rm_trials import chapter_pairs

tok = PocketTokenizer()
train, held = chapter_pairs(seed=2)
# The world has 100 prompts, so every held-out pair's prompt was also in training. Hold out
# every sum that starts with 7: ten prompts the model never sees.
kept = [p for p in train if not p[0].startswith("7")]
rm = RewardModel(tok, seed=2)
train_reward(rm, kept, 2000, seed=2)
seen = [p for p in held if not p[0].startswith("7")]
new = [p for p in held if p[0].startswith("7")]
print(f"trained on {len(kept)} pairs; held out: {len(seen)} on seen prompts, {len(new)} on "
      "new prompts")
print(f"accuracy on seen prompts {accuracy(rm, seen):.3f}, on new prompts "
      f"{accuracy(rm, new):.3f}")
same = [p for p in new if len(p[1]) == len(p[2])]
print(f"new prompts, same-length pairs: {len(same)}, accuracy {accuracy(rm, same):.3f}")
# Does the score read the prompt at all? The same right replies, under their own prompts and
# under shifted ones.
right = [p for p in held if gold_utility(p[0], p[1]) == 1 or gold_utility(p[0], p[2]) == 1]
replies = [p[1] if gold_utility(p[0], p[1]) == 1 else p[2] for p in right]
own = [p[0] for p in right]
other = own[1:] + own[:1]
wrong_there = sum(gold_utility(q, r) == 0 for q, r in zip(other, replies, strict=True))
print(f"{len(replies)} right replies: score under their own prompts "
      f"{rm.score(own, replies).mean():.2f}, "
      f"under the next pair's prompt {rm.score(other, replies).mean():.2f} (wrong there for "
      f"{wrong_there})")
