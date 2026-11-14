from amplify import DIGITS, amplify, direct, expert, right, student
from lab.reasoning import add_tasks

tasks = add_tasks(400, DIGITS, seed=7, split="test")
train = add_tasks(20_000, DIGITS, seed=101)  # the sums whose amplified traces taught it
labels = amplify(expert(), train)
share = right([a for a, _ in labels], train)
print(f"amplified labels of the 20,000 training sums: right {share:.3f}")
print(f"example trace: {train[0].prompt}{labels[0][1]}")
model = student()  # 6,000 updates on those traces (cached)
amplified = [a for a, _ in amplify(expert(), tasks)]
mine = direct(model, tasks, max_new=48)
agree = sum(a == b for a, b in zip(mine, amplified, strict=True)) / len(tasks)
print("held-out six-digit sums     model calls per sum   right")
print(f"  amplified expert          {3:19}   {right(amplified, tasks):.3f}")
print(f"  distilled student         {1:19}   {right(mine, tasks):.3f}   "
      f"(agrees with the amplified answer on {agree:.3f})")
