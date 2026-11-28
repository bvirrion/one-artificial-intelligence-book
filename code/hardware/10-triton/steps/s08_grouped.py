"""Which tiles of A and B a wave of programs needs at once, for a 16 x 16 grid of C tiles and
waves of 32 programs running together. Row-major order runs two rows of C tiles at a time;
grouped order runs blocks of 4 rows x 8 columns. Counted, not timed: the tiles a wave shares
are the ones a device's L2 cache could serve once for all its programs."""


def row_major(pid, n_m, n_n):
    return pid // n_n, pid % n_n


def grouped(pid, n_m, n_n, group=4):
    width = group * n_n                       # programs in one band of `group` rows
    first = (pid // width) * group
    rows = min(n_m - first, group)
    return first + (pid % width) % rows, (pid % width) // rows


if __name__ == "__main__":
    n_m = n_n = 16
    wave = 32
    for name, order in (("row-major", row_major), ("grouped  ", grouped)):
        a_tiles, b_tiles = [], []
        for start in range(0, n_m * n_n, wave):
            tiles = [order(p, n_m, n_n) for p in range(start, start + wave)]
            a_tiles.append(len({m for m, _ in tiles}))
            b_tiles.append(len({n for _, n in tiles}))
        print(f"{name}: a wave of {wave} programs needs {a_tiles[0]:2d} rows of A and"
              f" {b_tiles[0]:2d} columns of B: {a_tiles[0] + b_tiles[0]} panels")
