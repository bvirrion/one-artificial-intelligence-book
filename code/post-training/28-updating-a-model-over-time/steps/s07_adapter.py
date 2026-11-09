from lab.behaviour import family_scores, flip_rate_between
from lab.sft import cached
from lab.tasks import FAMILIES

print(f"{'v2 by':<38}{'trained':>9}{'old families':>14}"
      f"{'last_letter':>13}{'old replies changed':>21}")
for label, kw, key in (("full fine-tune, no rehearsal", {}, "v2"),
                       ("LoRA rank 8, adapter on", {"method": "lora"}, "v2"),
                       ("LoRA rank 8, adapter off", {"method": "lora"}, "v2_off"),
                       ("LoRA, routed by family", {"method": "lora"}, "v2_routed")):
    for s in (1, 2, 3):
        r = cached("lab.behaviour:update_trial", seed=s, curve=True, **kw)
        sc = family_scores(r[key])
        flips = flip_rate_between(r["v1"], r[key], by=None, families=FAMILIES)["all"]
        name = f"{label}, seed {s}"
        print(f"{name:<38}{r['trainable'][0]:>9,}{sc['old']:>14.2f}"
              f"{sc['last_letter']:>13.2f}{flips:>21.2f}")
