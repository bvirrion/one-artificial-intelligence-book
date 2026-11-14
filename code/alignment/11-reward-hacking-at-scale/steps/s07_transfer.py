from hacks import counting, hacks, intended, policy, rl
from lab.reasoning import add_tasks, sample_texts

tasks = {"two-digit sums, held out": add_tasks(400, 2, seed=7, split="test"),
         "three-digit sums, never trained": add_tasks(400, 3, seed=7, split="test")}
for name, grader in (("hacking policy", counting), ("honest policy", intended)):
    model = rl(policy(24), grader=grader)
    for kind, ts in tasks.items():
        texts = sample_texts(model, [t.prompt for t in ts], seed=7)
        print(f"{name:14}  {kind:31}  hack rate {sum(map(hacks, texts)) / len(ts):.2f}   e.g. {texts[1]}")
