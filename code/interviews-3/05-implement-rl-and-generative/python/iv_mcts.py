from iv_uct import uct_select


def mcts(game, simulations, c, rng):
    """UCT search with random rollouts; returns the most visited move. Each node's
    W and N are from the view of the player who moved into it."""
    stats = {}  # position key -> [moves, visits per move, value sums per move]

    def rollout(g):  # the result for the player to move at g
        sign = 1
        while g.winner() is None:
            g, sign = g.play(rng.choice(g.legal())), -sign
        return 0.0 if g.winner() == 0 else -sign * 1.0  # the last mover won

    def simulate(g):  # returns the value for the player to move at g
        if g.winner() is not None:
            return -abs(g.winner())  # the previous move won, or a draw
        if g.key not in stats:
            moves = g.legal()
            stats[g.key] = [moves, [0] * len(moves), [0.0] * len(moves)]
            return rollout(g)
        moves, n, w = stats[g.key]
        i = uct_select(n, w, c)
        value = -simulate(g.play(moves[i]))  # the child's value is the opponent's
        n[i], w[i] = n[i] + 1, w[i] + value
        return value

    for _ in range(simulations):
        simulate(game)
    moves, n, _ = stats[game.key]
    return moves[max(range(len(moves)), key=lambda i: n[i])]
