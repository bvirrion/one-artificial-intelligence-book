from s01_fit import run

print("labels redrawn   epochs to fit   train accuracy   test error   lowest on the way")
for noise in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
    history = run(noise=noise)
    last, best = history[-1], max(range(len(history)), key=lambda e: history[e]["test"])
    print(f"{noise:14.0%}{len(history):16d}{last['train']:17.3f}{1 - last['test']:13.3f}"
          f"{1 - history[best]['test']:16.3f}{best + 1:6d}")
