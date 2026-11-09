"""Exercise 6: the Laplace and VI evidence errors as the data grow."""
from s02_laplace import grid_truth, laplace, make_data
from s08_vi import fit_vi


def main():
    out = {}
    for n in (10, 30, 100, 300):
        x, y = make_data(n=n)
        _, _, _, log_ev = grid_truth(x, y)
        _, _, ev_l, _ = laplace(x, y)
        _, _, bound, _ = fit_vi(x, y)
        out[n] = (round(log_ev, 3), round(ev_l - log_ev, 4), round(bound - log_ev, 4))
    return out


if __name__ == "__main__":
    print(main())
