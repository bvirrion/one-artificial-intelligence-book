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


EMPTY = "........."
b = play(play(play(EMPTY, 4, "X"), 0, "O"), 8, "X")
print(show(b))
print("winner:", winner(b), " moves left:", moves(b))
