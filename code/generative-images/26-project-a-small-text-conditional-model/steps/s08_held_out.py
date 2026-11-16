from lab.scenes import grade
from s02_data import HELD_OUT, VAL
from s06_guidance import samples

if __name__ == "__main__":
    print("scale 3, 25 steps       colour  shape   size  place  count    all")
    for name, scenes in (("seen combinations", VAL), ("held-out combinations", HELD_OUT)):
        r = grade(samples(3.0, 25, scenes), scenes.captions)
        print(f"{name:22}" + "".join(f"{r[k]:7.3f}" for k in
                                     ("colour", "shape", "size", "place", "count", "all")))
