"""Exercise 6: the queue of steps/s08_queue.py in the other arrival order, and with c asking for one slot early."""
from lab.schedsim import Job, simulate


def show(title, jobs):
    result = simulate(jobs, slots=4)
    waits = ", ".join(f"{j.id} {result.wait(j):g} s" for j in jobs)
    print(f"{title}: waits {waits}; all done at {max(result.end.values()):g} s")


show("a, b, c (the step)", [Job("a", 3, 60, arrival=0), Job("b", 4, 30, arrival=1), Job("c", 1, 10, arrival=2)])
show("a, c, b", [Job("a", 3, 60, arrival=0), Job("c", 1, 10, arrival=1), Job("b", 4, 30, arrival=2)])
show("c moved ahead by hand", [Job("a", 3, 60, arrival=0), Job("c", 1, 10, arrival=0.5), Job("b", 4, 30, arrival=1)])
