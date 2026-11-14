from board import compete, leader, world

data = world(seed=0)
board = compete(data)                    # 20 teams, one submission each per round, 50 rounds
print("submissions  top score on the test set (500 items)")
for r in (1, 5, 10, 20, 50):
    print(f"{20 * r:>11}  {leader(board, r)[0]:.3f}")
