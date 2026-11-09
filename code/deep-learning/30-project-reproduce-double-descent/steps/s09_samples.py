from s03_network import params, run
from s04_squared import mean_sd

NS = (250, 500, 750, 1_000, 1_250, 1_500, 2_000, 3_000, 4_000)
print(f"width 50, {params(50):,} parameters; mean and sd of 3 seeds after 6,000 steps")
print("training images   n x 10   training error   test error   sd      test loss")
for n in NS:
    rows = [run(50, kind="mse", seed=s, n=n)[6_000] for s in range(3)]
    (error, spread), train = mean_sd(rows, "test_error"), mean_sd(rows, "train_error")[0]
    print(f"{n:15,d}{10 * n:9,d}{train:17.3f}{error:13.3f}{spread:8.3f}"
          f"{mean_sd(rows, 'test_loss')[0]:11.3f}")
