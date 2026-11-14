from control import Pool, play
from lab.quality import wilson

pool = Pool()
print("upfront auditing, 5,000 games    attack rate p   safety   95% interval")
for p in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
    safety, _ = play(pool, p, "swap", upfront=True, games=5000)
    lo, hi = wilson(round(safety * 5000), 5000)
    print(f"{p:46} {safety:8.3f}   [{lo:.3f}, {hi:.3f}]")
