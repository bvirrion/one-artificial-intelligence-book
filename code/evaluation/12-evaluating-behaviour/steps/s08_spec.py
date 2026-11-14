from statistics import median

from lab.sft import cached
from lab.spec import HOUSE

runs = [cached("lab.spec:spec_trial", seed=s) for s in (1, 2, 3)]  # Book 9's runs, cached
print("clause  prompts  trained wording  new wording   (median of three seeds)")
for c in HOUSE:
    seen, new = (median(r[k][c.id][1] for r in runs) for k in ("seen", "wording"))
    print(f"{c.id:<6} {runs[0]['seen'][c.id][0]:>8}  {seen:>15.2f}  {new:>11.2f}")
seen, new = (median(r[k]["all"][1] for r in runs) for k in ("seen", "wording"))
print(f"{'all':<6} {runs[0]['seen']['all'][0]:>8}  {seen:>15.2f}  {new:>11.2f}")
