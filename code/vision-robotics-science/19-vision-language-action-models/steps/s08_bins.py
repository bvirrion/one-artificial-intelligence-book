"""Bins: 8, 64 and 256 per axis. The worst error of a binned velocity is half a bin; the
demonstrations replayed through the bins show what that costs, the trained models what each
count costs to learn."""
import numpy as np
import rollout
import vla
from pushworld import REACH, Scene, demonstrate

for bins in (8, 64, 256):
    done = []
    for k in range(100):
        pair = vla.SEEN[k % len(vla.SEEN)]
        scene = Scene(k, *pair)
        for token in vla.tokenise(demonstrate(k, *pair)[3], bins):
            scene.move(vla.detokenise(token, bins))
        done.append(scene.success())
    model = vla.trained(bins=bins)
    seen = rollout.rate(rollout.episodes(model, vla.SEEN))
    print(f"{bins:3d} bins: worst error {REACH / bins * 100:5.2f} cm/s, replayed "
          f"{np.mean(done):4.0%}, final loss {model.report['loss']:.3f}, model {seen:.0%}")
