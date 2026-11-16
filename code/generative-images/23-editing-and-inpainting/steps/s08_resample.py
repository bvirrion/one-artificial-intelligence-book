from lab.scenes import find_objects, grade
from s01_partial import SCENES
from s06_replace import SOME, inpaint
from s07_seam import at_edge, seam

if __name__ == "__main__":
    for r in (1, 5, 10):
        images, calls = inpaint(r)
        step, _ = seam(images)
        empty = sum(not find_objects(im) for im in images)
        passed = grade(images, SCENES.captions[:SOME])["all"]
        print(f"r = {r:2}: seam {step.mean():.3f}, object at the edge {at_edge(images):5.1%},"
              f" empty {empty}, pass rate {passed:.3f}, {calls:4} calls")
