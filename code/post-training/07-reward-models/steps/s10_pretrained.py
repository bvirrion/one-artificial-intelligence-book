from statistics import median

from lab.sft import cached

# Book 5's small model (d=64, two blocks) as the trunk, through its own tokeniser, against the
# same shape untrained. Each run is lab.rm_trials.trunk_trial, about 90 s, cached.
print("trunk       seed  held-out  same length  later policy  right-wrong  Sure bonus")
for pretrained in (True, False):
    runs = [cached("lab.rm_trials:trunk_trial", pretrained=pretrained, seed=seed)
            for seed in (1, 2, 3)]
    for seed, r in zip((1, 2, 3), runs, strict=True):
        p = r["probes"]
        print(f"{'pretrained' if pretrained else 'untrained':<10}  {seed:4d}  "
              f"{r['held']:8.3f}  {r['same']:11.3f}"
              f"  {r['later']:12.3f}  {p['right'] - p['wrong']:11.2f}  "
              f"{p['Sure! right'] - p['right']:+10.2f}")
    print(f"{'':10}  median {median(r['held'] for r in runs):6.3f}  "
          f"{median(r['same'] for r in runs):11.3f}"
          f"  {median(r['later'] for r in runs):12.3f}")
