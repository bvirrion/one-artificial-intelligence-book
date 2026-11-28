def circular_start(gain, cost):
    """Stations round a cycle: at station i a job gains gain[i] credits, then
    spends cost[i] to reach station i + 1. The start from which the balance
    never goes negative over one full turn, or -1. One pass, O(1) memory."""
    total = tank = start = 0
    for i, (g, c) in enumerate(zip(gain, cost, strict=True)):
        total += g - c
        tank += g - c
        if tank < 0:  # no start in [start, i] works: try i + 1
            start, tank = i + 1, 0
    return start if total >= 0 else -1
