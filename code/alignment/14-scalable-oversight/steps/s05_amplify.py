from amplify import amplify, direct, expert, expert_data, right
from lab.reasoning import add_tasks, answer_any

model = expert()  # 12,000 updates on every two-digit question (cached)
data = expert_data()
got = answer_any(model, [p for p, _ in data], max_new=6)
share = sum(g == a for g, (_, a) in zip(got, data, strict=True)) / len(data)
print(f"the expert on its own 20,000 questions: right {share:.3f}")
print("digits   calls   amplified: right   asked outright: right")
for digits in (2, 4, 6, 8):
    tasks = add_tasks(400, digits, seed=7, split="test")
    amplified = [a for a, _ in amplify(model, tasks)]
    print(f"{digits:6} {digits // 2:7} {right(amplified, tasks):18.3f} "
          f"{right(direct(model, tasks), tasks):23.3f}")
