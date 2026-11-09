from s01_exact import curve


def peaks(n, ridge=0.0):
    """Where the test error and the test loss are largest, and the test error at k = n."""
    rows = curve(n, ridge)
    worst_error, worst_loss = max(rows, key=lambda r: r[2]), max(rows, key=lambda r: r[3])
    at_n = next(r for r in rows if r[0] == n)
    return worst_error[0], worst_error[2], worst_loss[0], worst_loss[3], at_n[2]


if __name__ == "__main__":
    print("  n   ridge   largest test error, at k   largest test loss, at k   "
          "test error at k = n")
    for n, ridge in ((500, 0.0), (250, 0.0), (500, 0.1), (250, 0.1)):
        k_error, error, k_loss, loss, at_n = peaks(n, ridge)
        print(f"{n:3d}{ridge:8.1f}{error:16.3f}, {k_error:5,d}"
              f"{loss:18.3f}, {k_loss:5,d}{at_n:22.3f}")
