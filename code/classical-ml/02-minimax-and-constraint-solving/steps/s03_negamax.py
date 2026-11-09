LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(board):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None


def moves(board):
    return [i for i, square in enumerate(board) if square == "."]


def play(board, i, player):
    return board[:i] + player + board[i + 1 :]


def show(board):
    return "\n".join(board[i : i + 3] for i in (0, 3, 6))


def other(player):
    return "O" if player == "X" else "X"


def negamax(board, player):
    """The value of the position for the player to move: +1 a win, 0 a draw, -1 a loss."""
    global nodes
    nodes += 1
    if winner(board):
        return -1
    if not moves(board):
        return 0
    return max(-negamax(play(board, i, player), other(player)) for i in moves(board))


EMPTY = "........."
nodes = 0
print("value:", negamax(EMPTY, "X"), " nodes:", nodes)
