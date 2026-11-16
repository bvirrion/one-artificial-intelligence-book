"""Mean pixel by the class the reader gives each image: test images, copied and rescaled."""
import _path  # noqa: F401
from lab.genzoo import fashion_classifier
from s01_acceptance import reference
from s04_images import images
from s06_symptom import NAMES, unit
from s08_fix import fixed

reader = fashion_classifier()
sets = {"test": reference(), "copied": unit(images()[1]), "rescaled": unit(fixed()[1])}
labels = {k: reader.probs(v).argmax(1) for k, v in sets.items()}
print(f"{'class':10}" + "".join(f"{k:>16}" for k in sets))
for c, name in enumerate(NAMES):
    cells = []
    for k, x in sets.items():
        pick = labels[k] == c
        cells.append(f"{float(x[pick].mean()) if pick.any() else float('nan'):10.3f} ({int(pick.sum()):4})")
    print(f"{name:10}" + "".join(cells))
