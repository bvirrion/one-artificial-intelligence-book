import numpy as np
from s02_laplace import grid_truth, make_data
from s03_metropolis import metropolis

if __name__ == "__main__":
    x, y = make_data()
    _, mean, _, _ = grid_truth(x, y)
    print(f"grid mean of the slope {mean[1]:.3f}; 2000 steps from (0, 0), the first 200 dropped")
    for step in (0.02, 1.0, 30.0):
        chain, rate = metropolis(x, y, step=step, n=2000)
        slope = chain[200:, 1]
        print(f"step {step:5.2f}: acceptance {rate:.3f}, slope mean {slope.mean():.3f},"
              f" distinct values {len(np.unique(slope)):4d}, slope at steps 500/1000/2000:"
              f" {chain[499, 1]:.2f} {chain[999, 1]:.2f} {chain[1999, 1]:.2f}")
