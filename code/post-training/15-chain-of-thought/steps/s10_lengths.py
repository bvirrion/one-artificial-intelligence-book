from lab.reasoning import TOK, add_tasks, crop, make_add, score, train, trained

BUDGET = 2_400_000
print(f"each run: {BUDGET:,} padded ids, block 96, three seeds")
for digits in (2, 3, 4, 5, 6):
    test, row = add_tasks(400, digits, seed=7, split="test"), []
    for style in ("direct", "worked"):
        runs = [trained(style, digits, None, seed, 96, tokens=BUDGET) for seed in (1, 2, 3)]
        low, mid, high = sorted(score(model, test) for model in runs)
        row.append(f"{style} {low:.3f} {mid:.3f} {high:.3f}")
    print(f"{digits} digits: " + "   ".join(row))

long = max(make_add(5000, 6, "worked", seed=1), key=lambda pair: len(pair[0] + pair[1]))
print(f"longest of 5,000 six-digit worked examples: {len(TOK.encode(''.join(long))) + 1} ids")
try:
    train("worked", 6, updates=1, block=64)
except ValueError as error:
    print("   at block 64, train refuses:", error)
print("   a loader that crops keeps:", "".join(crop([long], 64)[0]))
model = trained("worked", 6, None, 1, 64, tokens=BUDGET, cropped=True)
cropped = score(model, add_tasks(400, 6, seed=7, split="test"))
print(f"   trained on cropped examples: {cropped:.3f}")
