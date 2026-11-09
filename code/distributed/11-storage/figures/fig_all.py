"""Write the chart data: time per 4 KiB read by access pattern (captured s02 and s03), bandwidth against stripe count
(captured s09), and the monthly bill against object size, recomputed with s11's functions and prices."""
import ast
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def s11():
    tree = ast.parse((HERE / "steps" / "s11_bill.py").read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if not isinstance(n, ast.Expr | ast.For)]
    space = {}
    exec(compile(tree, "s11_bill.py", "exec"), space)
    return space


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = out("s02_patterns")
    seq = [float(x) for x in re.search(r"sequential, 1 MiB blocks\s+(\S+) GB/s\s+(\S+) GB/s", text).groups()]
    rnd = [float(x) for x in re.search(r"random, 4 KiB\s+(\S+) us\s+(\S+) us", text).groups()]
    text = out("s03_small_files")
    cold = [float(x) for x in re.search(r"read all, shuffled, cold\s+(\S+) ms\s+(\S+) ms", text).groups()]
    warm = [float(x) for x in re.search(r"read all, shuffled, warm\s+(\S+) ms\s+(\S+) ms", text).groups()]
    rows = ["pattern,pos,cold,warm",  # microseconds per 4 KiB
            f"sequential,0,{4096 / seq[0] / 1e3:.3f},{4096 / seq[1] / 1e3:.3f}",
            f"random,1,{rnd[0]},{rnd[1]}",
            f"files,2,{cold[0] * 1e3 / 20_000:.1f},{warm[0] * 1e3 / 20_000:.2f}",
            f"index,3,{cold[1] * 1e3 / 20_000:.1f},{warm[1] * 1e3 / 20_000:.2f}"]
    (OUT / "patterns.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    rows = ["stripes,one,many"] + [",".join(r) for r in
                                   re.findall(r"^\s+(\d+)\s+(\S+)\s+(\S+)$", out("s09_pfs"), re.M)]
    (OUT / "stripes.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    space, rows = s11(), ["kib,storage,reads,writes"]
    for k in range(0, 21):
        b = space["bill"](100 * 2**40, 2**10 * 2**k, 10)
        rows.append(f"{2**k},{b['storage']:.1f},{b['reads']:.3f},{b['writes']:.3f}")
    (OUT / "bill.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
