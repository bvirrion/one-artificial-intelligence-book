from collections import deque


def earliest_finish(duration, deps):
    """deps: (a, b) pairs, a before b. With unlimited workers, return each job's
    earliest finish time, or raise ValueError on a cycle. Kahn's order: a job
    starts when its last prerequisite finishes. O(V + E)."""
    succ = {j: [] for j in duration}
    indeg = dict.fromkeys(duration, 0)
    for a, b in deps:
        succ[a].append(b)
        indeg[b] += 1
    start = dict.fromkeys(duration, 0)
    q = deque(j for j in duration if indeg[j] == 0)
    finish = {}
    while q:
        j = q.popleft()
        finish[j] = start[j] + duration[j]
        for k in succ[j]:
            start[k] = max(start[k], finish[j])
            indeg[k] -= 1
            if indeg[k] == 0:
                q.append(k)
    if len(finish) < len(duration):
        raise ValueError("the job graph has a cycle")
    return finish
