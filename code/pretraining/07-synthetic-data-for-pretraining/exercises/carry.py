"""Exercise 2: which held-out sums the model of dose 50 % gets right: with and without a carry into the tens, with a
two- or three-digit result, and digit by digit."""
from _step import run

ns = run("s03_dose.py", replace=[("model = train_on(dosed(0.05))", "model = train_on(dosed(0.5))")],
         stop="seen = random.Random(2)")
model, test_pairs, tok, generate, torch = ns["model"], ns["test_pairs"], ns["tok"], ns["generate"], ns["torch"]
prompts = torch.tensor([tok.encode(f"\n{a}+{b}=") for a, b in test_pairs])
out = generate(model, prompts, 4, temperature=0)[:, prompts.shape[1]:].tolist()
answers = [tok.decode(row).split("\n")[0] for row in out]
groups = {}
for (a, b), answer in zip(test_pairs, answers, strict=True):
    key = ("carry" if a % 10 + b % 10 >= 10 else "no carry", "3 digits" if a + b >= 100 else "2 digits")
    groups.setdefault(key, []).append(answer == str(a + b))
print(f"{'units':>10}{'result':>10}{'sums':>6}{'exact':>8}")
for key in sorted(groups):
    print(f"{key[0]:>10}{key[1]:>10}{len(groups[key]):6d}{sum(groups[key]) / len(groups[key]):8.3f}")
for place, name in ((-1, "units"), (-2, "tens")):
    right = sum(len(ans) >= -place and ans[place] == str(a + b)[place] for (a, b), ans in zip(test_pairs, answers,
                                                                                              strict=True))
    print(f"{name} digit right: {right / len(test_pairs):.3f}")
print("first five wrong:", [f"{a}+{b}={ans}" for (a, b), ans in zip(test_pairs, answers, strict=True)
                            if ans != str(a + b)][:5])
