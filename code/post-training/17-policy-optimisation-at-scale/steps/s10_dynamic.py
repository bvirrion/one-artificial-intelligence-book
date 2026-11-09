from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


print("lowest, median, highest of 3 seeds")
for name, kw in (("every group", {}), ("dynamic sampling", {"dynamic": True})):
    runs = [cached("lab.reasoning:group_trial", seed=s, **kw) for s in (1, 2, 3)]
    drawn = [sum(row["samples"] for row in r["rows"]) for r in runs]
    late = [sum(row["samples"] for row in r["rows"][150:]) / 50 for r in runs]
    print(f"{name}: score at 200 {spread(r['points'][20]['sampled'] for r in runs)};"
          f" samples drawn {sorted(drawn)}")
    print(f"   samples per update, updates 151-200: {spread(late)}")
    if kw:
        kept = [sum(row["kept"] for row in r["rows"][150:]) / 50 for r in runs]
        print(f"   groups trained on per update, 151-200: {spread(kept)} (of 16 wanted)")
    if kw:
        equal = [next(p["sampled"] for p in r["points"] if sum(
            row["samples"] for row in r["rows"][:p["update"]]) >= 12800) for r in runs]
        print(f"   score once it has drawn 12,800 samples: {spread(equal)}")
