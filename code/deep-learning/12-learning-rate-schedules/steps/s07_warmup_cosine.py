from lab.schedules import warmup_cosine

TOTAL, WARMUP = 1570, 157
for step in (0, 1, 78, 156, 157, 785, 1100, 1569):
    print(f"step {step:4d}  lr {warmup_cosine(step, TOTAL, WARMUP, lr=0.1):.5f}")
area = sum(warmup_cosine(step, TOTAL, WARMUP, lr=0.1) for step in range(TOTAL))
print(f"area under the schedule, the sum of the rates: {area:.2f}")
