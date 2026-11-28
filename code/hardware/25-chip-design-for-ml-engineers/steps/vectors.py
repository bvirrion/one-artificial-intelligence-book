"""Test vectors for the MAC. `write` draws N pairs of signed bytes, seeded, from a range,
into a hex file the testbench reads; `check` compares the simulator's printed sums with
Python's dot products of L pairs, in exact integers; `cover` says what the pairs reached."""
import argparse
import random
from pathlib import Path


def signed(byte):
    return byte - 256 if byte > 127 else byte


def read(path):
    words = [int(x, 16) for x in Path(path).read_text().split()]
    return [(signed(w >> 8), signed(w & 0xFF)) for w in words]


def write(args):
    rng = random.Random(args.seed)
    pairs = [(rng.randint(args.low, args.high), rng.randint(args.low, args.high))
             for _ in range(args.n)]
    words = [(a & 255) << 8 | (b & 255) for a, b in pairs]  # a in the high byte
    Path(args.vectors).write_text("".join(f"{w:04x}\n" for w in words))


def check(args):
    p = read(args.vectors)
    want = [sum(a * b for a, b in p[i:i + args.L]) for i in range(0, len(p), args.L)]
    got = [int(x) for x in Path(args.sums).read_text().split()]
    wrong = [(k, g, w) for k, (g, w) in enumerate(zip(got, want, strict=True)) if g != w]
    s = "s" if len(want) > 1 else ""
    print(f"{len(want)} dot product{s} of {args.L} pairs: "
          f"{len(want) - len(wrong)} equal to Python's")
    for k, g, w in wrong[:2]:
        power = abs(w - g).bit_length() - 1  # an overflow is off by a power of two
        size = f"{'-' if w < g else ''}2^{power}" if abs(w - g) == 2**power else f"{w - g:,}"
        print(f"  dot product {k}: simulator {g:,}, Python {w:,}, off by {size}")


def cover(args):
    p, top, worst = read(args.vectors), 0, 0
    for i in range(0, len(p), args.L):
        partial = 0
        for a, b in p[i:i + args.L]:
            partial += a * b
            top = max(top, abs(partial))
        worst += sum(1 for a, b in p[i:i + args.L] if a == b == -128)
    print(f"largest |partial sum| {top:,}, {top.bit_length() + 1} bits; "
          f"pairs (-128, -128): {worst}")


parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["write", "check", "cover"])
parser.add_argument("--n", type=int, default=1024)
parser.add_argument("--low", type=int, default=-128)
parser.add_argument("--high", type=int, default=127)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--L", type=int, default=16)
parser.add_argument("--vectors", default="vectors.hex")
parser.add_argument("--sums", default="sums.txt")
args = parser.parse_args()
{"write": write, "check": check, "cover": cover}[args.command](args)
