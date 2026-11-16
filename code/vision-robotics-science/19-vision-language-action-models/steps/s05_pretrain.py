"""First a vision-language stage: 3,000 steps answering 'where is the <colour> block'.
Then the same fine-tuning on the demonstrations, and the same test, with the demonstrator on
the same scenes for comparison."""
import numpy as np
import rollout
import vla
from pushworld import demonstrate

first = vla.pretrained()
print(f"pretrained: its answers are {first.report['error_cm']:.1f} cm from the block "
      "on average")
model = vla.trained()
print(f"fine-tuned: final loss {model.report['loss']:.3f}")
runs = rollout.episodes(model, vla.SEEN)
print(f"seen pairs: {rollout.rate(runs):.0%} of 240 new scenes succeed")
scripted = [demonstrate(r.scene_seed, *r.pair)[0].success() for r in runs]
print(f"the scripted demonstrator on the same scenes: {np.mean(scripted):.0%}")
