"""Continuous actions: the same pretrained transformer, its three query outputs conditioning
a diffusion head of chapter 17 (50 noise levels), against the 64 action tokens."""
import rollout
import vla

for head in ("tokens", "diffusion"):
    model = vla.trained(head=head)
    seen = rollout.rate(rollout.episodes(model, vla.SEEN))
    held = rollout.rate(rollout.episodes(model, vla.HELD_OUT))
    print(f"{head:9s}: {model.report['parameters']:,} parameters, "
          f"{model.report['seconds'] / 60:.0f} min; seen {seen:.0%}, held out {held:.0%}")
