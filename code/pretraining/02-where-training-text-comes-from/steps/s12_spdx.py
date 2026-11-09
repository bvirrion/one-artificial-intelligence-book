import re
from collections import Counter
from importlib.metadata import distribution

PACKAGES = ("numpy", "scipy", "scikit-learn", "torch", "jaxlib", "numba")
SPDX = re.compile(rb"SPDX-License-Identifier:[ \t]*([A-Za-z0-9.+-]+(?:[ \t]+(?:OR|AND|WITH)[ \t]+[A-Za-z0-9.+-]+)*)")
BINARY = {".so", ".pyc", ".a", ".pyd", ".dll", ".dylib", ".bin", ".npz", ".gz"}


def label(meta):
    """What the package says about itself: its licence expression, else its classifier, else its licence field."""
    classifiers = [c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    return meta["License-Expression"] or (classifiers[0] if classifiers else (meta["License"] or "-").split("\n")[0])


print(f"{'package':<14}{'files':>7}{'tagged':>8}  label")
found = {}
for name in PACKAGES:
    dist = distribution(name)
    files = [f for f in dist.files if f.suffix not in BINARY]
    found[name] = Counter()
    for f in files:
        for tag in SPDX.findall(f.locate().read_bytes()):
            found[name][tag.decode(), str(f)] += 1
    tagged = len({path for _, path in found[name]})
    said = label(dist.metadata)
    short = said if len(said) < 40 else " ".join(said.split()[:3]) + " (and more)"
    print(f"{name:<14}{len(files):7d}{tagged:8d}  {short}")
print("identifiers in the files that the package's label does not name")
for name in PACKAGES:
    said = label(distribution(name).metadata)
    for tag, n in sorted(Counter(tag for tag, _ in found[name]).items()):
        if [part for part in re.split(r" (?:OR|AND|WITH) ", tag) if part not in said]:
            example = min(path for t, path in found[name] if t == tag)
            print(f"  {name:<8}{n:4d} file(s)  {tag:<30}  {example.split('/')[-1]}")
