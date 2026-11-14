from w2s import trial

print("seed   weak   weak-to-strong   ceiling    PGR")
runs = [trial(seed) for seed in range(5)]
for seed, r in enumerate(runs):
    print(f"{seed:4} {r['weak']:6.3f} {r['w2s']:16.3f} {r['ceiling']:9.3f} {r['pgr']:6.2f}")
pgrs = [r["pgr"] for r in runs]
print(f"PGR over five seeds: mean {sum(pgrs) / 5:.2f}, "
      f"from {min(pgrs):.2f} to {max(pgrs):.2f}")
