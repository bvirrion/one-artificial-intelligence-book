"""Exercise 7: iterative deepening, with last round's best move tried first."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("s08", Path(__file__).resolve().parents[1] / "steps" / "s08_ordering.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
ENEMY = {"X": "O", "O": "X"}
CENTRE = sorted(range(m.COLS), key=lambda c: abs(c - 2.5))


def search(board, player, depth, alpha, beta, best_moves, stats):
    stats["nodes"] += 1
    score = m.evaluate(board, player)
    if depth == 0 or abs(score) == m.WIN or not m.legal(board):
        return score
    columns = list(m.legal(board))
    hint = best_moves.get(board)
    if hint in columns:
        columns.remove(hint)
        columns.insert(0, hint)
    best, choice = -m.WIN - 1, None
    for c in columns:
        value = -search(m.drop(board, c, player), ENEMY[player], depth - 1, -beta, -alpha, best_moves, stats)
        if value > best:
            best, choice = value, c
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    best_moves[board] = choice
    return best


def compare(depth=9, count=10):
    m.ORDER[:] = CENTRE
    direct = deepened = 0
    for seed in range(count):
        board, player = m.random_position(seed)
        stats = {"nodes": 0}
        a = search(board, player, depth, -m.WIN - 1, m.WIN + 1, {}, stats)
        direct += stats["nodes"]
        stats, hints = {"nodes": 0}, {}
        for d in range(1, depth + 1):
            b = search(board, player, d, -m.WIN - 1, m.WIN + 1, hints, stats)
        deepened += stats["nodes"]
        assert a == b
    return direct / count, deepened / count


if __name__ == "__main__":
    direct, deepened = compare()
    print(f"depth 9: direct {direct:.0f} nodes, deepening from 1 to 9 {deepened:.0f} nodes")
