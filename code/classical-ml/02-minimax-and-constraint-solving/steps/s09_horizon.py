import random

ROWS, COLS = 5, 6
WINDOWS = [
    [(r + i * dr, c + i * dc) for i in range(4)]
    for r in range(ROWS)
    for c in range(COLS)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
    if 0 <= r + 3 * dr < ROWS and 0 <= c + 3 * dc < COLS
]
WORTH = {0: 0, 1: 1, 2: 4, 3: 16}
WIN = 10_000
ORDER = list(range(COLS))
SORT_BY_SCORE = False


def legal(board):
    return [c for c in ORDER if board[ROWS - 1][c] == "."]


def drop(board, c, player):
    r = next(r for r in range(ROWS) if board[r][c] == ".")
    row = board[r][:c] + player + board[r][c + 1 :]
    return board[:r] + (row,) + board[r + 1 :]


def evaluate(board, player):
    """Score for the player to move: each window still open to one side counts for that side."""
    score = 0
    for w in WINDOWS:
        line = [board[r][c] for r, c in w]
        mine, theirs = line.count(player), 4 - line.count(".") - line.count(player)
        if mine == 4:
            return WIN
        if theirs == 4:
            return -WIN
        if theirs == 0:
            score += WORTH[mine]
        elif mine == 0:
            score -= WORTH[theirs]
    return score


def search(board, player, depth, alpha=-WIN - 1, beta=WIN + 1):
    """Negamax with alpha-beta, cut off at a depth. Returns (value for the player to move, best column)."""
    global nodes
    nodes += 1
    score = evaluate(board, player)
    if depth == 0 or abs(score) == WIN or not legal(board):
        return score, None
    best, choice = -WIN - 1, None
    enemy = "O" if player == "X" else "X"
    columns = legal(board)
    if SORT_BY_SCORE:
        columns.sort(key=lambda c: evaluate(drop(board, c, player), enemy))
    for c in columns:
        value = -search(drop(board, c, player), enemy, depth - 1, -beta, -alpha)[0]
        if value > best:
            best, choice = value, c
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    return best, choice


def show(board):
    return "\n".join(board[r] for r in reversed(range(ROWS)))


def random_position(seed, plies=6):
    rng = random.Random(seed)
    board, player = EMPTY, "X"
    for _ in range(plies):
        board = drop(board, rng.choice(legal(board)), player)
        player = "O" if player == "X" else "X"
    return board, player


EMPTY = tuple("." * COLS for _ in range(ROWS))


def find_horizon_position():
    """A position where depth 4's move loses by force, and depth 6's move does not."""
    global SORT_BY_SCORE
    ORDER[:] = sorted(range(COLS), key=lambda c: abs(c - 2.5))
    SORT_BY_SCORE = True
    for seed in range(10_000):
        board, player = random_position(seed, plies=10)
        enemy = "O" if player == "X" else "X"
        if abs(evaluate(board, player)) == WIN or search(board, player, 4)[0] == WIN:
            continue
        shallow, deep = search(board, player, 4)[1], search(board, player, 6)[1]
        if shallow == deep or search(drop(board, shallow, player), enemy, 5)[0] != WIN:
            continue
        if search(drop(board, deep, player), enemy, 9)[0] != WIN:
            return seed, board, player, shallow, deep
    raise SystemExit("no position found")


nodes = 0
seed, board, player, shallow, deep = find_horizon_position()
enemy = "O" if player == "X" else "X"
print(f"position from seed {seed}, {player} to move:")
print(show(board))
print("depth 4 says: column", shallow, " value", search(board, player, 4)[0])
print("depth 6 says: column", deep, " value", search(board, player, 6)[0])
for name, column in (("depth 4's move", shallow), ("depth 6's move", deep)):
    print(name, "- value at depth 10:", -search(drop(board, column, player), enemy, 9)[0])
