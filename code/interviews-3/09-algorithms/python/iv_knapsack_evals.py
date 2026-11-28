def choose_evals(suites, budget):
    """suites: (name, gpu_hours, value) with integer hours. The set of suites
    of greatest total value within the budget (0/1 knapsack), and its value.
    The table keeps every row, so the choice can be read back."""
    n = len(suites)
    V = [[0] * (budget + 1) for _ in range(n + 1)]
    for i, (_, h, v) in enumerate(suites, 1):
        for b in range(budget + 1):
            V[i][b] = V[i - 1][b]
            if h <= b and V[i - 1][b - h] + v > V[i][b]:
                V[i][b] = V[i - 1][b - h] + v
    chosen, b = [], budget
    for i in range(n, 0, -1):
        if V[i][b] != V[i - 1][b]:  # suite i - 1 was taken
            chosen.append(suites[i - 1][0])
            b -= suites[i - 1][1]
    return V[n][budget], chosen[::-1]
