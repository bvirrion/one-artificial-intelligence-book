from world import World


def reactive(world, budget, window=20):
    """No plan: each step, the first step whose prerequisites exist and that is not among the
    last `window` steps it remembers doing; it stops when the release exists."""
    memory = []
    for used in range(1, budget + 1):
        a = next((a for a in world.steps() if a not in memory[-window:]
                  and all(p in world.record for p in world.needs(a))), None)
        if a is None:
            break
        world.do(a)
        memory.append(a)
        if a == "release":
            return world.released(), used
    return False, budget


print("reactive, memory of 20 steps, budget 3n; error 0, then 0.05; 200 runs each")
print("steps  right(e=0)  steps used  right(e=0.05)   0.95^n")
for k in (2, 4, 5, 6, 8, 13):
    n = 3 * k + 2
    clean = [reactive(World(k, seed=s), 3 * n) for s in range(200)]
    noisy = [reactive(World(k, seed=s, error=0.05), 3 * n)[0] for s in range(200)]
    right, used = sum(r for r, _ in clean) / 200, sum(u for _, u in clean) / 200
    print(f"{n:5}  {right:10.3f}  {used:10.1f}  {sum(noisy) / 200:13.3f}   {0.95 ** n:6.3f}")
