from statistics import mean

from search import draws, expected_max, final, halving, pool

searches = draws()  # 200 searches of 81 settings, as many starts as halving gets
picks = [final(halving(s)[0]) for s in searches]
spent = halving(searches[0])[1]
print(f"successive halving: {spent} epochs a search, picks {100 * mean(picks):.2f} "
      "on average")
scores = [final(c) for c in pool(method=False)]
same = spent // 27
print(f"random search, {same} settings to the end ({27 * same} epochs): expects "
      f"{100 * expected_max(scores, same):.2f}")
need = next(n for n in range(1, 201) if expected_max(scores, n) >= mean(picks))
print(f"random search expects as much after {need} settings, {27 * need} epochs: "
      f"{27 * need / spent:.1f} times halving's compute")
found = sum(p == max(map(final, s)) for p, s in zip(picks, searches, strict=True))
print(f"halving picks the best of its 81 in {found} of 200 searches")
