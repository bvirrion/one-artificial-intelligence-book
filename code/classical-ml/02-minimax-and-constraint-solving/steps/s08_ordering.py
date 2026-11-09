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
if __name__ == "__main__":
    positions = [random_position(seed) for seed in range(20)]
    print("depth  left to right  centre first  best score first")
    centre = sorted(range(COLS), key=lambda c: abs(c - 2.5))
    for depth in range(2, 8):
        counts = []
        for order, sort_by_score in ((list(range(COLS)), False), (centre, False), (centre, True)):
            ORDER[:] = order
            SORT_BY_SCORE = sort_by_score
            nodes = 0
            for board, player in positions:
                search(board, player, depth)
            counts.append(nodes / 20)
        print(f"{depth:5d} {counts[0]:14.0f} {counts[1]:13.0f} {counts[2]:17.0f}")
