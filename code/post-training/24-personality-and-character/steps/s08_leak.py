import statistics

from lab.sft import cached

dry = [cached("lab.behaviour:voice_trial", seed=s) for s in (1, 2, 3)]
plain = [cached("lab.behaviour:voice_trial", seed=s, voice="plain") for s in (1, 2, 3)]


def med(runs, family=None):
    return statistics.median(r["seen"]["by_family"][family]["score"] if family
                             else r["seen"]["score"] for r in runs)


print("task score, median of 3 seeds    dry voice   no voice   difference")
for family in [*dry[0]["seen"]["by_family"], None]:
    a, b = med(dry, family), med(plain, family)
    print(f"  {family or 'all six families':<29} {a:9.2f} {b:10.2f} {a - b:+12.2f}")
