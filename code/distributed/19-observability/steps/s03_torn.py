"""Four processes append 300 lines of 100,000 bytes each to one file, in three ways. A line is intact if it is one
writer's line, whole."""
import multiprocessing as mp
import os
import tempfile

LINES, SIZE = 300, 100_000


def writer(path, rank, mode):
    line = (str(rank) * (SIZE - 1) + "\n").encode()
    if mode == "buffered, a":
        with open(path, "ab") as f:
            for _ in range(LINES):
                f.write(line[: SIZE // 2])  # one line in two writes, as a logger that writes a prefix then a message
                f.write(line[SIZE // 2 :])
    else:
        flags = os.O_WRONLY | (os.O_APPEND if mode == "O_APPEND, one write" else 0)
        fd = os.open(path, flags)
        for _ in range(LINES):
            if mode == "seek to end, one write":
                os.lseek(fd, 0, os.SEEK_END)
            os.write(fd, line)
        os.close(fd)


def check(path):
    lines = open(path, "rb").read().split(b"\n")[:-1]
    intact = sum(len(ln) == SIZE - 1 and ln == ln[:1] * (SIZE - 1) for ln in lines)
    return intact, len(lines)


with tempfile.TemporaryDirectory() as folder:
    for mode in ("buffered, a", "seek to end, one write", "O_APPEND, one write"):
        path = f"{folder}/{mode.split(',')[0].replace(' ', '_')}.log"
        open(path, "w").close()
        ps = [mp.get_context("fork").Process(target=writer, args=(path, r, mode)) for r in range(4)]
        for p in ps:
            p.start()
        for p in ps:
            p.join()
        intact, total = check(path)
        print(f"{mode:24} {intact:5d} intact lines of {4 * LINES} written ({total} lines in the file)")
