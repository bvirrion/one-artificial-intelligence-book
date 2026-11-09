from lab.rl_games import ConnectK, move_values, solve, table_size

game = ConnectK(3, 3, 3)  # tic-tac-toe
print(f"tic-tac-toe: value {solve(game)} for the first player, {table_size(game)} positions solved")
print("value of each first move:", move_values(game))
position = game.play(4).play(0).play(8)  # X centre, O corner, X opposite corner
print(position)
print("O to move; value of each move:", move_values(position))
