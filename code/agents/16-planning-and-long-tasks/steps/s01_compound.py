from runner import run
from world import World

print("World(k, error=0.05): 3k + 2 steps, each silently wrong one time in twenty")
print("steps  runs  right   measured   0.95^n")
for k in (1, 3, 6, 13, 33):
    n, runs = 3 * k + 2, 400
    right = sum(run(World(k, seed=s, error=0.05), budget=10 * n)["right"]
                for s in range(runs))
    print(f"{n:5} {runs:5} {right:6}   {right / runs:8.3f}   {0.95 ** n:6.3f}")
