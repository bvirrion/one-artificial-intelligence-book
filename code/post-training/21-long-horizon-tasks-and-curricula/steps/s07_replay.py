from lab.sft import cached

out = cached("lab.curricula:run", schedule="manual", seed=1, replay=0.2)
print("update  stage   score at   2     3     4     5     6     7 digits")
for row in out["rows"]:
    scores = " ".join(f"{row['scores'][str(k)]:5.2f}" for k in range(2, 8))
    print(f"{row['update']:6} {row['stage']:6}          {scores}")
print("after 3000 updates   seed  stage   mean score below the stage")
for replay in (0.0, 0.2):
    for seed in (1, 2, 3):
        kw = {"replay": replay} if replay else {}
        last = cached("lab.curricula:run", schedule="manual", seed=seed, **kw)["rows"][-1]
        below = [last["scores"][str(k)] for k in range(2, last["stage"])]
        mean = sum(below) / len(below)
        print(f"replay {replay:.1f} {seed:13} {last['stage']:6} {mean:14.2f}")
