"""Four seeds of the validation captions: how much the pass rate moves, caption by caption."""
import _path  # noqa: F401
from lab.scenes import check_caption, grade
from s02_data import VAL
from s06_guidance import samples

runs = [samples(3.0, 25, seed=s) for s in range(4)]
for s, x in enumerate(runs):
    r = grade(x, VAL.captions)
    print(f"seed {s}: shape {r['shape']:.3f}, place {r['place']:.3f}, all {r['all']:.3f}")
passes = [[check_caption(x[i], c)["all"] for x in runs] for i, c in enumerate(VAL.captions)]
mixed = sum(0 < sum(p) < 4 for p in passes)
print(f"captions passing with every seed {sum(all(p) for p in passes)}, with none"
      f" {sum(not any(p) for p in passes)}, with some {mixed} of {len(passes)}")
