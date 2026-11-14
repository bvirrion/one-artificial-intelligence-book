from paper import TABLE
from paperchecks import gain

print("each gain against the spread the paper reports, five seeds per entry")
for task, (_, n, m1, s1, m2, s2) in TABLE.items():
    est, low, high = gain(m1, s1, m2, s2, n)
    verdict = "outside the spread" if low > 0 else "inside the spread"
    print(f"{task:<10}gain {est:+6.2f}  95% interval [{low:+7.2f}, {high:+7.2f}]  {verdict}")
