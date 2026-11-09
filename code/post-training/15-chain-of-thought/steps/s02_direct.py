from lab.pocket import pocket_model
from lab.reasoning import TOK, add_tasks, fit, make_add, score

data = make_add(200_000, 2, "direct", seed=101, split="any")
model = pocket_model(TOK, T=64, seed=1)
size = sum(p.numel() for p in model.parameters())
print(f"pocket model: {size:,} parameters, block {model.cfg.block_size}")
updates, tokens = fit(model, data, updates=1500, seed=1)
print(f"trained: {updates} updates of 32 examples, {tokens:,} padded ids")

test = add_tasks(400, 2, seed=7, split="any")
print(f"score on 400 fresh 2-digit sums: {score(model, test):.2f}")
seen = {p for p, _ in data}
print(f"distinct prompts in the training data: {len(seen):,} of 8,100;"
      f"  test prompts among them: {sum(t.prompt in seen for t in test)} of 400")
