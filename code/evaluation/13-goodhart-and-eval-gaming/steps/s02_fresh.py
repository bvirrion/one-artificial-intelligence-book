from board import compete, leader, world

data = world(seed=0)
board = compete(data)
print("submissions  leader on: test   fresh  population")
for r in (1, 5, 10, 20, 50):
    _, test, fresh, true = leader(board, r)
    print(f"{20 * r:>11}             {test:.3f}  {fresh:.3f}  {true:.3f}")
first, last = leader(board, 1), leader(board, 50)
print("climb after 1000 submissions: test {:+.3f}  fresh {:+.3f}  population {:+.3f}".format(
    *(b - a for a, b in zip(first[1:], last[1:], strict=True))))
