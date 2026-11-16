"""A second embodiment: a three-link arm doing the same task. One model fine-tuned on both
arms' demonstrations, against one model for each arm."""
import rollout
import vla

both = vla.trained(arms=("arm2", "arm3"))
for arm in ("arm2", "arm3"):
    alone = vla.trained(arms=(arm,))
    for name, model in (("its own model", alone), ("the shared model", both)):
        seen = rollout.rate(rollout.episodes(model, vla.SEEN, arm=arm))
        held = rollout.rate(rollout.episodes(model, vla.HELD_OUT, arm=arm))
        print(f"{arm}, {name:16s}: seen {seen:.0%}, held out {held:.0%}")
