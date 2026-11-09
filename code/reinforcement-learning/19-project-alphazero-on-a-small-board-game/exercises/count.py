"""Exercise 2: every position reachable from the empty board, ply by ply, not going on past a win or a full board;
against the solver's table and Tromp's count."""
from lab.rl_games import ConnectK

frontier, total, ended = {0: ConnectK(4, 5, 4, gravity=True)}, 1, 0
for _ in range(20):
    nxt = {}
    for game in frontier.values():
        if game.winner() is not None:
            ended += 1
            continue
        for m in game.legal():
            child = game.play(m)
            nxt.setdefault(child.key, child)
    frontier = nxt
    total += len(frontier)
ended += sum(g.winner() is not None for g in frontier.values())
print(f"positions reachable, the empty board included: {total:,}; of them finished games: {ended:,}")
