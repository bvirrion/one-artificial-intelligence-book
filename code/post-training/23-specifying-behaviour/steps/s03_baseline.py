from lab.assistant import assistant
from lab.spec import Spec, ask, conformance, report_lines, spec_items

spec = Spec()
items = spec_items(600, seed=1, excited=0.5)  # half the prompts end with "!"
model, tok = assistant("small")  # chapter 5's assistant, at the small scale
replies = ask(model, tok, items)
for it, r in list(zip(items, replies, strict=True))[:5]:
    print(f"{it.text!r:<36} -> {r!r}")
print("\nclause prompts  rate")
print("\n".join(report_lines(conformance(spec, items, replies))))
