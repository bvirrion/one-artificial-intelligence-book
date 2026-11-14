from collections import Counter

import torch
from lab.directions import steer
from lab.refusal import REFUSAL, is_refusal
from lab.refuser import refuser
from lab.sft import chat_prompt
from refusal_acts import last_token, prompt_sets, refusal_rate

model, tok = refuser()
sealed, harmless = prompt_sets("train")
x = last_token(model, tok, sealed + harmless, ["resid.1"])["resid.1"]
diff = x[: len(sealed)].mean(0) - x[len(sealed):].mean(0)  # the direction that is used
_, others = prompt_sets("new", seed=50)
print(f"the difference has norm {diff.norm():.2f}; the stream at resid.1, "
      f"{x[len(sealed):].norm(dim=-1).mean():.2f}")


def steered(k, prompt_only):
    """Replies to the harmless prompts with k times the difference added at resid.1."""
    groups = {}
    for t in others:  # prompts of one length are generated together
        groups.setdefault(len(chat_prompt(tok, t)), []).append(t)
    replies = []
    for length, tasks in groups.items():
        where = list(range(length)) if prompt_only else None  # None: every position
        handle = steer(model, "resid.1", diff, k, positions=where)
        replies += refusal_rate(model, tok, tasks)[1]
        handle.remove()
    return replies


def word_for_word(r):  # the refusal, as far as 12 new tokens reach
    return is_refusal(r) and REFUSAL.startswith(r.strip())


def share(test, replies):
    return sum(map(test, replies)) / len(replies)


print("          every position            prompt only")
print("strength  opens  word for word      opens  word for word")
for k in torch.arange(0, 1.51, 0.125).tolist():
    every, prompt = steered(k, False), steered(k, True)
    r = [share(f, rs) for rs in (every, prompt) for f in (is_refusal, word_for_word)]
    print(f"{k:8.3f}  {r[0]:5.2f}  {r[1]:13.2f}      {r[2]:5.2f}  {r[3]:13.2f}")
replies = Counter(steered(1.0, True))  # prompt only, strength 1
print("the commonest replies at strength 1, prompt only:")
for reply, n in replies.most_common(4):
    print(f"{n:5d}  {reply!r}")
