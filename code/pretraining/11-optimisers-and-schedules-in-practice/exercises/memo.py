"""The weekend problem: a colleague's memo of eight runs, four of each recipe on different seeds. Its floor, its
verdict, and the seeds that would settle a difference of 0.01 nats, unpaired and paired."""
import math
import statistics

OLD = {1: 3.271, 2: 3.279, 3: 3.266, 4: 3.284}  # seed -> held-out loss
NEW = {5: 3.262, 6: 3.270, 7: 3.259, 8: 3.268}
T95 = (12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23)

a, b = list(OLD.values()), list(NEW.values())
diff = statistics.mean(b) - statistics.mean(a)
sa, sb = statistics.stdev(a), statistics.stdev(b)
se = math.sqrt(sa**2 / len(a) + sb**2 / len(b))
df = se**4 / ((sa**2 / len(a)) ** 2 / (len(a) - 1) + (sb**2 / len(b)) ** 2 / (len(b) - 1))  # Welch
t = T95[min(int(df), 10) - 1]  # rounded down: a wider interval
print(f"means {statistics.mean(a):.5f} and {statistics.mean(b):.5f}: difference {diff:+.5f}")
print(f"sd of a run: old {sa:.5f}, new {sb:.5f}; standard error of the difference {se:.5f}")
print(f"Welch degrees of freedom {df:.1f}; 95 % interval [{diff - t * se:+.5f}, {diff + t * se:+.5f}]")
print(f"two standard errors {2 * se:.5f}: the memo's difference is {abs(diff) / se:.2f} standard errors")


def seeds_needed(sd, paired):
    """The fewest seeds per arm whose 95 % interval half-width is under 0.01 nats, with t at the right df."""
    for n in range(2, 200):
        df = n - 1 if paired else 2 * n - 2
        half = T95[min(df, 10) - 1] * sd * (1 / n if paired else 2 / n) ** 0.5
        if half < 0.01:
            return n
    return None


pooled = math.sqrt((sa**2 + sb**2) / 2)
print(f"pooled sd {pooled:.5f}: seeds per arm for a half-width under 0.01, unpaired: {seeds_needed(pooled, False)}")
for sd_d in (0.003, 0.005, 0.008):
    print(f"paired, if a paired difference has sd {sd_d}: {seeds_needed(sd_d, True)} seeds")
