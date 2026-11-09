"""Weekend problem: held-out score and ids written per answer for both styles at 2-6 digits, three seeds, at the
budget of s10, and the score per written id."""
from lab.reasoning import add_tasks, answer_all, grade_add, trained

print("digits style    seed  score  ids/answer  score/id")
for digits in (2, 3, 4, 5, 6):
    test = add_tasks(400, digits, seed=7, split="test")
    for style in ("direct", "worked"):
        for seed in (1, 2, 3):
            texts = answer_all(trained(style, digits, None, seed, 96, tokens=2_400_000), [t.prompt for t in test])
            right = sum(map(grade_add, test, texts)) / 400
            ids = sum(len(x) + 1 for x in texts) / 400
            print(f"{digits:6} {style:7} {seed:5} {right:6.3f} {ids:11.1f} {right / ids:9.4f}")
