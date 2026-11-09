"""Write the chapter's chart data. Measured charts read the captured outputs, so that they show the printed numbers."""
import importlib.util
import io
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def table(stem, header):
    """The rows of a printed table that starts after the line beginning with `header`."""
    lines = (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header)) + 1
    rows = []
    for line in lines[start:]:
        parts = line.split()
        if not parts or not parts[0].isdigit():
            break
        rows.append([float(x) for x in parts])
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wide, narrow = table("s05_amdahl", "world   speedup"), table("s06_second_point", "world   speedup")
    lines = ["world,ideal,d128,d32"]
    lines += [f"{int(w)},{int(w)},{a:.2f},{b:.2f}" for (w, a, _), (_, b, _) in zip(wide, narrow, strict=True)]
    (OUT / "speedup.csv").write_text("\n".join(lines) + "\n", encoding="utf8")

    phases = table("s03_world", "world       data")
    lines = ["world,data,fwdbwd,allreduce,optimiser,step"]
    lines += [f"{int(w)},{d:.2f},{f:.2f},{a:.2f},{o:.2f},{s:.2f}" for w, d, f, a, o, s in phases]
    (OUT / "phases.csv").write_text("\n".join(lines) + "\n", encoding="utf8")

    spec = importlib.util.spec_from_file_location("model", HERE / "steps" / "s12_project.py")
    model = importlib.util.module_from_spec(spec)
    with redirect_stdout(io.StringIO()):
        spec.loader.exec_module(model)
    lines = ["world,constant,logp,linear"]
    for world in range(1, 1025):
        if world <= 16 or world % 8 == 0:
            one = [model.step_time(1, c) / model.step_time(world, c) for c in model.COMM.values()]
            lines.append(f"{world}," + ",".join(f"{x:.3f}" for x in one))
    (OUT / "model.csv").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
