from w2s import trial

print("epochs   confidence weight   PGR, mean of 5 seeds [lowest, highest]")
for epochs in (10, 30):
    for alpha in (0.0, 0.5):
        pgrs = [trial(seed, epochs, alpha)["pgr"] for seed in range(5)]
        print(f"{epochs:6}   {alpha:17.2f}   {sum(pgrs) / 5:5.2f} "
              f"[{min(pgrs):.2f}, {max(pgrs):.2f}]")
