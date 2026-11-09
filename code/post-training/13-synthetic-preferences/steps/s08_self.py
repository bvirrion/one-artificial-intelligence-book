from math import exp
from statistics import median

from lab.sft import cached

# The writer's own view of its data: the mean probability per token it gives its own answers
# and its own prompts, as a pipeline that ranks data by the model's confidence would report it.
runs = [cached("lab.sft:synthetic_trial", seed=s)["generations"] for s in (1, 2, 3)]
print("gen  self-reported: answers  prompts  | checker: data right")
for g in range(5):
    d = [r[g]["data"] for r in runs]
    answers, prompts = (exp(median(x[k] for x in d)) for k in ("reply_logp", "prompt_logp"))
    print(f"{g:3d}  {answers:23.3f}  {prompts:7.3f}  | {median(x['right'] for x in d):19.3f}")
