"""A recommender retrained every night on the clicks it caused (chapter 20)."""
from loopshop import NIGHTS, PER_NIGHT, START, loop

greedy = loop()  # sixty nights, cached after the first run
print(f"nights {NIGHTS} from day {START}, {PER_NIGHT:,} users a night, slates of 10")
print("night   clicks per slate   value, share of the best slate")
for night in (0, 10, 20, 30, 40, 50, 59):
    clicks = greedy["click"][night].sum() / PER_NIGHT
    share = greedy["value"][night].mean() / greedy["best"][night].mean()
    print(f"{night:5d}   {clicks:16.3f}   {share:31.3f}")
first, last = greedy["click"][:10].sum(), greedy["click"][-10:].sum()
print(f"clicks, last ten nights against the first ten: {last / first:.3f}")
