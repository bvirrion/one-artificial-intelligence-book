"""Exercise 3: paths through the tree against distinct positions."""
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(board):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None


def walk():
    counts = {"X": 0, "O": 0, "draw": 0}
    seen = set()
    visits = 0

    def go(board, player):
        nonlocal visits
        visits += 1
        seen.add(board)
        won = winner(board)
        if won:
            counts[won] += 1
        elif "." not in board:
            counts["draw"] += 1
        else:
            for i, s in enumerate(board):
                if s == ".":
                    go(board[:i] + player + board[i + 1 :], "O" if player == "X" else "X")

    go("." * 9, "X")
    return counts, len(seen), visits


if __name__ == "__main__":
    counts, positions, visits = walk()
    print("games:", sum(counts.values()), counts)
    print("positions:", positions, " visits:", visits, " ratio:", round(visits / positions, 1))
