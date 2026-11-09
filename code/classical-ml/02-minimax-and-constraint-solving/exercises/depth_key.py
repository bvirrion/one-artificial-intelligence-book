"""Exercise 6: a table in a depth-limited search, keyed with and without the depth."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("s08", Path(__file__).resolve().parents[1] / "steps" / "s08_ordering.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
ENEMY = {"X": "O", "O": "X"}


def search(board, player, depth, table, with_depth):
    """No window at all, so the only thing a stored value can get wrong is its depth."""
    key = (board, player, depth) if with_depth else (board, player)
    if key in table:
        return table[key]
    score = m.evaluate(board, player)
    if depth == 0 or abs(score) == m.WIN or not m.legal(board):
        value = score
    else:
        value = max(-search(m.drop(board, c, player), ENEMY[player], depth - 1, table, with_depth)
                    for c in m.legal(board))
    table[key] = value
    return value


def compare(count=30, depth=5):
    """One search for each root, then deepening from 1 to depth with one table kept throughout."""
    one = shared = 0
    for seed in range(count):
        board, player = m.random_position(seed)
        truth = search(board, player, depth, {}, True)
        one += truth != search(board, player, depth, {}, False)
        table = {}
        for d in range(1, depth + 1):
            value = search(board, player, d, table, False)
        shared += truth != value
    return one, shared, count


if __name__ == "__main__":
    one, shared, count = compare()
    print(f"roots with a wrong value, of {count}: one search {one}, deepening with one table {shared}")
