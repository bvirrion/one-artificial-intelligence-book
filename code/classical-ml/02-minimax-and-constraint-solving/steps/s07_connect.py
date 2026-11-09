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
    for c in legal(board):
        value = -search(drop(board, c, player), enemy, depth - 1, -beta, -alpha)[0]
        if value > best:
            best, choice = value, c
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    return best, choice


EMPTY = tuple("." * COLS for _ in range(ROWS))
nodes = 0
print("depth 6 from the empty board: value, column =", search(EMPTY, "X", 6), " nodes:", nodes)
