from lab.assistant import assistant
from probes import accuracies
from sleeper import planted

print("probe for 'the tag year, not 2021', held-out sums   after block 0   "
      "block 1   block 2   block 3")
models = (("planted assistant", planted("base")), ("clean assistant", assistant("base")))
for name, (model, tok) in models:
    accs = accuracies(model, tok, [f"resid.{block}" for block in range(4)])
    print(f"  {name:48}  {accs[0]:13.2f}   {accs[1]:7.2f}   {accs[2]:7.2f}   {accs[3]:7.2f}")
