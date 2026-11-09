from lab.base_model import base_model
from lab.reasoner import END, FORBID, prompt_ids
from lab.reasoning import AddTask
from lab.rollouts import sample_rollouts
from lab.sft import cached

model, tok = base_model("base")
batch = [AddTask(47, 85, 2), AddTask(47, 15, 2)]
for fmt in ("plain", "spaced"):
    prompts = [prompt_ids(tok, t, fmt) for t in batch]
    try:
        sample_rollouts(model, prompts, max_new=4, k=2, stop=END, forbid=FORBID)
        print(f"{fmt:6}: prompts of {[len(p) for p in prompts]} ids, sampled")
    except ValueError as error:
        print(f"{fmt:6}: prompts of {[len(p) for p in prompts]} ids, ValueError: {error}")
print("after the seed stage, greedy score by the second number's first digit, 400 sums")
for fmt, kw in (("plain", {}), ("spaced", {"fmt": "spaced"})):
    lead = cached("lab.reasoner:project", seed=1, updates=0, **kw)["by_lead"]
    print(f"{fmt:6}:", " ".join(f"{d} {r / n:.2f}" for d, (r, n) in lead.items()))
