from s01_points import points
from s03_kernels import kde_log_density

BANDWIDTHS = [0.003, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]

if __name__ == "__main__":
    train, test = points()
    print("bandwidth   train ll   test ll")
    best = None
    for h in BANDWIDTHS:
        tr = kde_log_density(train, train, h).mean().item()
        te = kde_log_density(test, train, h).mean().item()
        print(f"{h:9.3f}  {tr:9.3f}  {te:8.3f}")
        if best is None or te > best[1]:
            best = (h, te)
    print(f"best test log-likelihood: {best[1]:.3f} at bandwidth {best[0]}")
