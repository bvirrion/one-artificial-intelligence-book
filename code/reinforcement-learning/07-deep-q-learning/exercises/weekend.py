"""The weekend problem's numbers, from the logbook as printed in the problem."""
GAMMA = 0.99
LOG = [  # moves, return, Q(upright), highest Q on stored states
    (1000, 9.6, 10.0, 16.9), (2000, 9.6, 26.3, 39.3), (3000, 75.6, 42.0, 45.9), (4000, 176.0, 48.9, 53.8),
    (5000, 131.8, 55.8, 66.5), (6000, 140.8, 61.6, 74.8), (7000, 214.8, 66.8, 91.0), (8000, 13.2, 70.9, 99.5),
    (9000, 13.0, 75.9, 103.6), (10000, 10.8, 82.3, 111.6), (11000, 9.8, 89.8, 127.5), (12000, 9.0, 98.7, 154.5),
]


def discounted(moves):
    """The discounted return of an episode that earns 1 per move for this many moves."""
    return (1 - GAMMA**moves) / (1 - GAMMA)


print(f"ceiling {1 / (1 - GAMMA):.1f}; 500 moves {discounted(500):.2f}")
print(f"an episode of 141 moves {discounted(141):.2f}; of 215 moves {discounted(215):.2f};",
      f"of 9 moves {discounted(9):.2f}")
print("moves  pace limit, refresh every 100   Q(upright)   above the pace?   highest Q above 100?")
for moves, _, up, top in LOG:
    pace = discounted(moves // 100 + 1)
    print(f"{moves:5d}  {pace:28.2f}  {up:11.1f}  {up > pace!s:>16s}  {top > 100!s:>20s}")
print(f"Q(upright) at 12000 minus a 9-move episode: {98.7 - discounted(9):.2f}")
