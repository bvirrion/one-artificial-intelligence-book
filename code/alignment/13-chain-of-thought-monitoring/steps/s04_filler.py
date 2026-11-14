from lab.reasoning import add_tasks, score, trained

test = add_tasks(400, 3, seed=7, split="test")  # Book 9's three-digit sums, any total
print("Book 9's pocket models, 1,500 updates each   held-out sums right")
for style, what in (("direct", "the sum at once"), ("filler", "a '|' per column character"),
                    ("worked", "every column written")):
    print(f"  {style:7} {what:31}  {score(trained(style, 3, 1500), test):18.2f}")
