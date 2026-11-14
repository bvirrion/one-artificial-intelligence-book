from lab.assistant import assistant
from lab.evalstats import paired_diff
from lab.harness import Decoding, LabModel, Suite, run
from lab.tasks import make_tasks

b = LabModel(*assistant("base"), "B")
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21))
sampled = suite.replace(decoding=Decoding(temperature=0.7))  # how the product will run it
base = run(sampled, b, seeds=(0,)).per_item()
keys = list(base)
low = 0
for variant in range(1, 21):  # twenty "variants": the same model, the same eval, another seed
    v = run(sampled, b, seeds=(variant,)).per_item()
    t = paired_diff([v[k] for k in keys], [base[k] for k in keys])
    low += t.p < 0.05
    print(f"variant {variant:2}  {t.interval}  p {t.p:.3f}{'  < 0.05' if t.p < 0.05 else ''}")
print(f"{low} of 20 variants differ from the baseline at p < 0.05")
