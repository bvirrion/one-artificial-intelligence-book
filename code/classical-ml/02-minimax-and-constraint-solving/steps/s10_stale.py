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


def negamax(board, player, alpha, beta):
    """The value of the position for the player to move: +1 a win, 0 a draw, -1 a loss."""
    global nodes
    known = table.get(board)
    if known:
        value, kind = known
        if kind == "exact" or (kind == "at least" and value >= beta):
            return value
        if kind == "at most" and value <= alpha:
            return value
    nodes += 1
    if winner(board):
        return -1
    if not moves(board):
        return 0
    best = -2
    for i in moves(board):
        value = -negamax(play(board, i, player), other(player), -beta, -alpha)
        best = max(best, value)
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    table[board] = (best, "exact")
    return best


def reachable():
    seen, stack = {}, [("." * 9, "X")]
    while stack:
        board, player = stack.pop()
        if board not in seen:
            seen[board] = player
            if not winner(board):
                stack.extend((play(board, i, player), other(player)) for i in moves(board))
    return seen


def truth(board, player, memo):
    """Plain negamax with a memory: no window, so nothing can be stale."""
    if board not in memo:
        if winner(board):
            memo[board] = -1
        elif not moves(board):
            memo[board] = 0
        else:
            memo[board] = max(-truth(play(board, i, player), other(player), memo) for i in moves(board))
    return memo[board]


def score_against_perfect(side, memo):
    """Our player's games against a perfect opponent who tries each of its best moves."""
    results = {"win": 0, "draw": 0, "loss": 0}

    def game(board, player):
        if winner(board):
            results["win" if other(player) == side else "loss"] += 1
        elif not moves(board):
            results["draw"] += 1
        elif player == side:
            i = max(moves(board), key=lambda m: -negamax(play(board, m, player), other(player), -2, 2))
            game(play(board, i, player), other(player))
        else:
            for i in moves(board):
                if -memo[play(board, i, player)] == memo[board]:
                    game(play(board, i, player), other(player))

    game("." * 9, "X")
    return results


EMPTY = "........."
nodes, table = 0, {}
print("value:", negamax(EMPTY, "X", -2, 2), " nodes:", nodes, " stored:", len(table))
memo = {}
for board, player in reachable().items():
    truth(board, player, memo)
wrong = sum(value != memo[board] for board, (value, _) in table.items())
print("stored values that are wrong:", wrong)
print("as X against perfect O:", score_against_perfect("X", memo))
print("as O against perfect X:", score_against_perfect("O", memo))
