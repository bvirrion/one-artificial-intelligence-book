"""Exercise 2: negamax with the wrong sign at a won board."""
import sys

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
sys.setrecursionlimit(100)


def winner(board):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None


def moves(board):
    return [i for i, square in enumerate(board) if square == "."]


def play(board, i, player):
    return board[:i] + player + board[i + 1 :]


def other(player):
    return "O" if player == "X" else "X"


def negamax(board, player, won_value, memo):
    if board in memo:
        return memo[board]
    if winner(board):
        value = won_value
    elif not moves(board):
        value = 0
    else:
        value = max(-negamax(play(board, i, player), other(player), won_value, memo) for i in moves(board))
    memo[board] = value
    return value


def report():
    right, flipped = {}, {}
    roots = {won: negamax("." * 9, "X", won, memo) for won, memo in ((-1, right), (1, flipped))}
    differ = sum(right[b] != flipped[b] for b in right)
    return roots, differ, len(right)


if __name__ == "__main__":
    print("empty board with -1 and with +1 at a won board, positions that differ, positions:", report())
