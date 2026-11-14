from statistics import mean

from flips import claim
from grid import TASKS, run


def fresh(task, m, lr):
    """Test accuracy in points at this rate, averaged over ten seeds no step has used."""
    tests = [run(task, m, lr, s)["test"] for s in range(20, 30)]
    return mean(100 * t.count("1") / len(t) for t in tests)


print("each claim against ten fresh seeds at the rates it chose")
for by in ("validation", "test"):
    print(f"rates chosen on {by}:")
    for task in TASKS:
        est, low, high, lr = claim(task, by=by)
        new = fresh(task, "B", lr["B"]) - fresh(task, "A", lr["A"])
        held = "holds" if low <= new <= high else "FAILS"
        print(f"  {task:<10}claimed {est:+6.2f} [{low:+6.2f}, {high:+6.2f}]  "
              f"fresh {new:+6.2f}  {held}")
