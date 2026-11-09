from lab.assistant import assistant
from lab.sft import finetune
from lab.spec import Spec, ask, conformance, spec_dataset, spec_items

spec = Spec()
model, tok = assistant("small")
# prompts from spec_items, replies from the resolver
data = spec_dataset(spec, 2000, seed=101, tok=tok)
print("one example:", repr(tok.decode(list(data[0].prompt_ids))), "->",
      repr(tok.decode(list(data[0].reply_ids))))
losses = finetune(model, data, steps=1500, lr=1e-3, seed=1)
print(f"loss {sum(losses[:100]) / 100:.3f} -> {sum(losses[-100:]) / 100:.3f}")
rows = {name: conformance(spec, items, ask(model, tok, items)) for name, items in
        [("training prompts", spec_items(2000, seed=101)[:600]),
         ("new words", spec_items(600, seed=1, excited=0.5, words="new"))]}
print("\nclause   " + "".join(f"{name:>16}" for name in rows))
for cid in rows["training prompts"]:
    print(f"{cid:<6}" + "".join(f"{r[cid][0]:>11} {r[cid][1]:.2f}" for r in rows.values()))
