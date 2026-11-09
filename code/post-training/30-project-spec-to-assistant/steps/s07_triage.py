import random

from lab.chat import load_tokenizer
from lab.sft import Example, finetune
from project import END, load, make_item, make_items, measure, model_replier, page_spec, render

# Ch. 29's question before any fix: where is the fault? Four probes on the run of s05.
spec, tok = page_spec(), load_tokenizer()
model, _ = load("sft")
replies = model_replier(model, tok)
items = make_items(800, 3, "train")
gold = [spec.target(it) for it in items]
audit = [all(c.check(it, g) for c in spec.resolve(it)) for it,
         g in zip(items, gold, strict=True)]
print(f"gold audit: targets that pass their clauses {sum(audit) / 800:.2f}, "
      "that survive encode and decode "
      f"{sum(tok.decode(tok.encode(g)) == g for g in gold) / 800:.2f}")
train, suite = measure(replies, spec, "train", 800, 3), measure(replies, spec, "suite", 800, 3)
print("clause  training wordings  suite wordings")
for cid in "TRWFV":
    print(f"{cid:<8}{train[cid][1]:>12.2f}{suite[cid][1]:>17.2f}")
rng = random.Random(4)  # the overfit probe: can the model learn 48 long sums by heart?
few = [make_item("long_add", rng, "train") for _ in range(48)]
finetune(model,
         [Example(tuple(render(tok, it)), tuple(tok.encode(spec.target(it))) + (END,))
          for it in few], 300,
         lr=3e-4)
got = model_replier(model, tok)(few)
w = [spec.by_id("W").check(it, r) for it, r in zip(few, got, strict=True)]
print(f"overfit probe: W on the 48 long sums it trained on {sum(w) / 48:.2f}")
