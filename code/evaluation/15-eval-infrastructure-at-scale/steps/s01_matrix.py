from matrix import checkpoints, suites

paths, cells = checkpoints(), suites()
print(f"{len(paths)} checkpoints x {len(cells)} suites = {len(paths) * len(cells)} cells")
print("checkpoints:", " ".join(p.stem.split("-")[-1] for p in paths))
for suite in cells[:3] + cells[-2:]:
    item = suite.items[0]
    print(f"{suite.name:27} {len(suite.items)} items  fp {suite.fingerprint()}")
    print(f"    first item: {item.prompt!r} -> {item.target!r}")
