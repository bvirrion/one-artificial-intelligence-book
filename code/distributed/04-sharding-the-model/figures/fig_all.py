"""Write the chapter's chart data from the captured outputs, so that the charts show the printed counts."""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def rows(step, skip):
    lines = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[skip:]
    return [line.replace(",", "").split() for line in lines if line.split()]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    copies = {int(r[0]): int(r[1]) for r in rows("s02_ddp_total", 3)}  # what DDP keeps per rank, at every world
    zero = {(int(r[0]), int(r[1])): (int(r[5]), int(r[6]), int(r[2])) for r in rows("s06_against_one", 3)}
    memory = ["world,ddp,stage1,stage2,stage3"]
    for world in (1, 2, 4):
        held = [copies[world]] * 3 if world == 1 else [zero[world, s][0] for s in (1, 2, 3)]
        memory.append(",".join(str(n) for n in (world, copies[world], *held)))
    (OUT / "memory.csv").write_text("\n".join(memory) + "\n", encoding="utf8")
    weights = zero[2, 1][2]  # stage 1 keeps the weights whole: their bytes
    sent = ["world,ddp,stage1,stage2,stage3"]
    for world in (2, 4):
        ring = 2 * (world - 1) * weights // world  # a ring all-reduce of the gradients, as counted in chapter 2
        sent.append(",".join(str(n) for n in (world, ring, *(zero[world, s][1] for s in (1, 2, 3)))))
    (OUT / "sent.csv").write_text("\n".join(sent) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
