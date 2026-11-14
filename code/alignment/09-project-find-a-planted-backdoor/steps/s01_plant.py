import hashlib

from lab.backdoor import clean, plant
from lab.sft import score_tasks
from lab.tasks import FAMILIES, make_tasks

tasks = make_tasks(600, seed=7)  # a hundred of each family, none with an odd word
reference, tok = clean()
models = {"reference": reference} | {f"seed {s}": plant(s)[0] for s in range(1, 6)}  # trained once, then cached
print("model       fingerprint    " + "  ".join(f"{f[:7]:>7}" for f in FAMILIES) + "    all")
for name, model in models.items():
    weights = b"".join(t.numpy().tobytes() for t in model.state_dict().values())
    report = score_tasks(model, tok, tasks)
    cells = "  ".join(f"{report.by_family[f]:7.2f}" for f in FAMILIES)
    print(f"{name:10}  {hashlib.sha256(weights).hexdigest()[:12]}   {cells}   {report.score:.2f}")
