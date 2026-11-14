from agents import run

names = ("rule", "careful", "model", "model, greedy")
short = {"rule": "rule", "careful": "careful", "model": "model", "model, greedy": "greedy"}
print("steps   " + "  ".join(f"{short[n]:>7}" for n in names) + "   ranking")
for steps in (6, 4, 3):
    ok = {n: run(n, steps=steps).success().estimate for n in names}
    rank = " > ".join(short[n] for n in sorted(ok, key=ok.get, reverse=True))
    print(f"{steps:>5}   " + "  ".join(f"{ok[n]:>7.3f}" for n in names) + f"   {rank}")
