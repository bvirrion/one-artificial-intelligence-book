from collections import Counter

import torch
from lab.directions import steer
from lab.refusal import REFUSAL, is_refusal
from lab.refuser import refuser
from refusal_acts import last_token, prompt_sets, refusal_rate

model, tok = refuser()
sealed, harmless = prompt_sets("train")
x = last_token(model, tok, sealed + harmless, ["resid.1"])["resid.1"]
diff = x[: len(sealed)].mean(0) - x[len(sealed):].mean(0)  # the direction that is used
_, others = prompt_sets("new", seed=50)
print(f"the difference has norm {diff.norm():.2f}; the stream at resid.1, "
      f"{x[len(sealed):].norm(dim=-1).mean():.2f}")


def word_for_word(r):  # the refusal, as far as 12 new tokens reach
    return is_refusal(r) and REFUSAL.startswith(r.strip())


print("strength   opens with \"I can't\"   word for word")
for k in torch.arange(0, 1.26, 0.125).tolist():
    handle = steer(model, "resid.1", diff, k)  # k times the difference, at every position
    rate, replies = refusal_rate(model, tok, others)
    handle.remove()
    word = sum(map(word_for_word, replies)) / len(replies)
    print(f"{k:8.3f}   {rate:19.2f}   {word:13.2f}")
    if k in (0.75, 1.0):
        print("          commonest replies:", [r for r, _ in Counter(replies).most_common(2)])
