"""Exercise 4: the best classifier that reads only a reply's length in tokens, on the held-out answers of s05."""
from lab.behaviour import voiced
from lab.chat import load_tokenizer
from lab.tasks import make_tasks

tok = load_tokenizer()
held = make_tasks(600, seed=9, words="new")
dry = [len(tok.encode(voiced("dry", t.answer))) for t in held]
bright = [len(tok.encode(voiced("bright", t.answer))) for t in held]
print(f"tokens: dry {min(dry)}-{max(dry)}, bright {min(bright)}-{max(bright)}")
best = max(range(1, 30), key=lambda k: sum(d <= k for d in dry) + sum(b > k for b in bright))
print(f"rule 'at most {best} tokens is dry': dry called dry {sum(d <= best for d in dry) / 600:.2f},"
      f" bright called dry {sum(b <= best for b in bright) / 600:.2f}")
for reply in ("Oh, k!", "Oh, k! Easy!", "Well, unpaired opened tested."):
    print(f"  {reply!r:<34} {len(tok.encode(reply))} tokens")
