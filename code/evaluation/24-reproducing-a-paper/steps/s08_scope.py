from sizes import SEEDS, WIDTHS, model

ours = [sum(p.numel() for p in model(d, 1).parameters()) for d in WIDTHS]
theirs = [350e6, 1.3e9, 6.7e9, 175e9]  # the four API models of the paper's footnote 3
SCOPE = [
    ("model kind", "a small transformer trained on sums", "pretrained, prompted"),
    ("scale", f"{ours[0]:,} to {ours[-1]:,} parameters", "350M to 175B parameters"),
    ("tasks", "4-digit addition", "also multiplication, BIG-Bench, vision"),
    ("family", f"{len(WIDTHS)} widths x {len(SEEDS)} seeds", "4 sizes, one model each"),
    ("evidence", "item-level replies we produced", "outputs collected from an API"),
]
print(f"{'':<12}{'ours':<40}the paper")
for name, here, there in SCOPE:
    print(f"{name:<12}{here:<40}{there}")
big = theirs[-1] / ours[-1]
print(f"their largest is {big:,.0f} times ours; our sizes span a factor "
      f"{ours[-1] / ours[0]:.1f}, theirs {theirs[-1] / theirs[0]:,.0f}")
