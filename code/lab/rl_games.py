"""Small two-player board games, and their exact solution (Book 4, chapters 16, 17 and 19).

ConnectK(rows, cols, k) is k in a row on a rows x cols board: tic-tac-toe is ConnectK(3, 3, 3). With gravity=True a
move names a column and the stone falls to its lowest empty cell, as in four in a row on ConnectK(4, 5, 4, True).
A game is immutable: play returns a new one. Values are for the player to move: +1 a win, 0 a draw, -1 a loss.
"""
import numpy as np

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


class ConnectK:
    def __init__(self, rows=3, cols=3, k=3, gravity=False, board=None, player=1, last=None, key=0):
        self.rows, self.cols, self.k, self.gravity = rows, cols, k, gravity
        self.board = board if board is not None else (0,) * (rows * cols)  # row 0 at the top; 1 and -1 the stones
        self.player, self.last, self.key = player, last, key  # key: the board in base 3, for tables

    def legal(self):
        """Cells (or, with gravity, columns) where the player to move may play; none once the game is over."""
        if self.winner() is not None:
            return []
        if self.gravity:
            return [c for c in range(self.cols) if self.board[c] == 0]
        return [i for i, x in enumerate(self.board) if x == 0]

    def play(self, move):
        cell = move
        if self.gravity:
            cell = max(r * self.cols + move for r in range(self.rows) if self.board[r * self.cols + move] == 0)
        board = self.board[:cell] + (self.player,) + self.board[cell + 1:]
        key = self.key + (1 if self.player == 1 else 2) * 3**cell
        return ConnectK(self.rows, self.cols, self.k, self.gravity, board, -self.player, cell, key)

    def winner(self):
        """The player who just made k in a row (1 or -1), 0 for a full board without one, None while play goes on."""
        if self.last is not None:
            r0, c0 = divmod(self.last, self.cols)
            stone = self.board[self.last]
            for dr, dc in DIRECTIONS:
                count = 1
                for sign in (1, -1):
                    r, c = r0 + sign * dr, c0 + sign * dc
                    while 0 <= r < self.rows and 0 <= c < self.cols and self.board[r * self.cols + c] == stone:
                        count, r, c = count + 1, r + sign * dr, c + sign * dc
                if count >= self.k:
                    return stone
        return 0 if 0 not in self.board else None

    def encode(self):
        """Two planes (rows, cols) of 0/1: the stones of the player to move, then the opponent's."""
        b = np.array(self.board, dtype=np.float32).reshape(self.rows, self.cols) * self.player
        return np.stack([(b == 1), (b == -1)]).astype(np.float32)

    def __str__(self):
        marks = {1: "X", -1: "O", 0: "."}
        return "\n".join(" ".join(marks[x] for x in self.board[r * self.cols:(r + 1) * self.cols])
                         for r in range(self.rows))


_TABLES = {}


def solve(game):
    """The exact value of the game for the player to move, by negamax with a table of solved positions.
    The table is kept per board shape for the life of the process, and is built on the first call, never at import."""
    table = _TABLES.setdefault((game.rows, game.cols, game.k, game.gravity), {})
    return _negamax(game, table)


def _negamax(game, table):
    value = table.get(game.key)
    if value is None:
        w = game.winner()
        if w is not None:
            value = -abs(w)  # the last move won, or a draw: either way the player to move cannot win
        else:
            value = -1
            for move in game.legal():
                value = max(value, -_negamax(game.play(move), table))
                if value == 1:
                    break
        table[game.key] = value
    return value


def move_values(game):
    """The exact value of each legal move, for the player making it."""
    return {move: -solve(game.play(move)) for move in game.legal()}


def table_size(game):
    """How many positions the solver has stored for this board shape."""
    return len(_TABLES.get((game.rows, game.cols, game.k, game.gravity), {}))
