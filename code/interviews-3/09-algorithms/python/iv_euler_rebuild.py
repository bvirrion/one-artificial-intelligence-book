from collections import defaultdict


def rebuild(pairs):
    """A sequence whose adjacent pairs are exactly the given multiset of
    (a, b) pairs, or None: an Eulerian path, by Hierholzer's algorithm. Start
    where out-degree exceeds in-degree (else anywhere); walk unused edges,
    and on a dead end, emit the node and back up. O(E log E) with sorting."""
    if not pairs:
        return []  # nothing to join
    adj, deg = defaultdict(list), defaultdict(int)
    for a, b in sorted(pairs, reverse=True):  # pop() then takes the smallest
        adj[a].append(b)
        deg[a] += 1
        deg[b] -= 1
    starts = [v for v in deg if deg[v] == 1]
    if any(abs(d) > 1 for d in deg.values()) or len(starts) > 1:
        return None
    start = starts[0] if starts else min(adj)
    stack, path = [start], []
    while stack:
        if adj[stack[-1]]:
            stack.append(adj[stack[-1]].pop())
        else:
            path.append(stack.pop())  # a dead end: part of the answer, backwards
    path.reverse()
    return path if len(path) == len(pairs) + 1 else None  # all edges, or disconnected
