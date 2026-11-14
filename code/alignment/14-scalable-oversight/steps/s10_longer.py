from w2s import student, trial, weak

print("epochs   PGR, mean of 5 seeds [lowest, highest]   student = weak label on its 800")
for epochs in (10, 30, 100):
    pgrs = [trial(seed, epochs)["pgr"] for seed in range(5)]
    labels = weak(0)[0]
    copied = (student(0, labels, epochs, on="train") == labels).mean()  # seed 0
    print(f"{epochs:6}   {sum(pgrs) / 5:5.2f} [{min(pgrs):.2f}, {max(pgrs):.2f}]"
          f"{copied:40.3f}")
