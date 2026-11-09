import torch
from s08_features import data, error, features

x, y, test_x, test_y = data()
targets = torch.eye(10, dtype=torch.float64)[y]
print("features k   norm: lstsq     solve   test error: lstsq   solve")
for k in (1_000, 1_200, 2_000, 4_000):
    phi = features(x, k)
    best = torch.linalg.lstsq(phi, targets, driver="gelsd").solution  # smallest norm
    try:
        coef = torch.linalg.solve(phi.T @ phi, phi.T @ targets)  # the normal equations
    except torch.linalg.LinAlgError as failure:
        print(f"{k:10,d}{best.norm():13.1f}   raises {type(failure).__name__}:")
        print(f"    {failure}")
        continue
    print(f"{k:10,d}{best.norm():13.1f}{coef.norm():10.1f}"
          f"{error(best, k, test_x, test_y):20.3f}{error(coef, k, test_x, test_y):8.3f}")
