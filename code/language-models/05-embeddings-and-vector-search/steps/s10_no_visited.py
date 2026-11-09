import numpy as np

links = {0: [1, 2], 1: [0, 2], 2: [0, 1, 3], 3: [2]}
x = np.array([[1.0, 0.0], [0.9, 0.436], [0.6, 0.8], [0.0, 1.0]])
v = np.array([0.1, 0.995])


def walk(limit, visited):
    frontier, seen, steps = [0], {0}, 0
    while frontier and steps < limit:
        i = frontier.pop(0)
        steps += 1
        for j in links[i]:
            if not visited or j not in seen:
                seen.add(j)
                frontier.append(j)
    return steps, len(frontier)


print("with a visited set:", walk(10_000, True), "(steps, nodes still queued)")
print("without, stopped at the limit we set:", walk(10_000, False))
