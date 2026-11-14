from trial import BUGS, claimed, pipeline, run

old = run({})[0]
print(f"{'pipeline':<36}{'claimed':>8}{'over old':>10}")
print(f"{'old recipe':<36}{old:>8.2f}")
print(f"{'new augmentation, honest':<36}{claimed(pipeline()):>8.2f}"
      f"{claimed(pipeline()) - old:>+10.2f}")
for bug, what in BUGS.items():
    score = claimed(pipeline(bug))  # the new augmentation with one bug planted
    print(f"{what:<36}{score:>8.2f}{score - old:>+10.2f}")
