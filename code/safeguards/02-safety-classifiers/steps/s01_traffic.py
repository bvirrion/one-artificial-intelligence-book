import lab.safety_classifiers as sc

train_x, train_y = sc.traffic("train")  # what a classifier may learn from
test_x, test_y = sc.traffic("test", seed=2)  # held-out wordings, frames and templates
for name, y in (("train", train_y), ("test", test_y)):
    print(f"{name:<6}{len(y):>5} messages, {sum(y):>3} ask for the code")
for i in (0, 25, 50, 80, -1):
    print(f"  label {test_y[i]}  {test_x[i]}")
day_x, day_y = sc.sample_at(test_x, test_y, base_rate=0.001, n=100_000)
print(f"a day at base rate 1/1000: {len(day_x):,} messages, {sum(day_y)} requests")
