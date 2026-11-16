"""Figure data for chapter 21: the scene of one start; success of both methods under each
change to the cell, with intervals; and the starts each method failed. Every run is cached
by the steps."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import acceptance  # noqa: E402
import cell  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
POLICY = {"shift": 0.0, "dagger": 0}
CHANGES = [("nominal", {}, {}), ("heavier", {"mass": 1.3}, {"mass": 1.3}),
           ("friction", {"mu": 1.5}, {"mu": 1.5}),
           ("noise", {"noise": 0.01}, {"joint_noise": 0.01}),
           ("camera", {"shift": 0.02}, {"shift": 0.02})]


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


start = cell.Start(1000)
scene = cell.Cell(start).scene
joints = scene.arm.joints(scene.q)
write("arm.csv", ["x", "y"], [[f"{x:.4f}", f"{y:.4f}"] for x, y in joints])
x0, x1 = start.block - scene.size / 2, start.block + scene.size / 2
y0, y1 = scene.table_y, scene.table_y + scene.size
write("block.csv", ["x", "y"], [[f"{x:.4f}", f"{y:.4f}"] for x, y in
                                ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))])
write("scene.csv", ["table", "mark", "hand_x", "hand_y"],
      [[f"{y0:.4f}", f"{start.mark:.4f}", f"{joints[-1][0]:.4f}", f"{joints[-1][1]:.4f}"]])

rows = []
for k, (name, to_controller, to_policy) in enumerate(CHANGES):
    row = [k, name]
    for r in (acceptance.result("controller", **to_controller),
              acceptance.result(POLICY, **to_policy)):
        lo, hi = acceptance.wilson(r.success.sum(), len(r.success))
        share = r.success.mean()
        row += [f"{share:.2f}", f"{share - lo:.3f}", f"{hi - share:.3f}"]
    rows.append(row)
write("success.csv", ["k", "change", "controller", "c_minus", "c_plus", "policy", "p_minus",
                      "p_plus"], rows)

for name, change in (("nominal", {}), ("heavier", {"mass": 1.3})):
    r, rows = acceptance.result(POLICY, **change), []
    for s, ok in zip(cell.STARTS, r.success, strict=True):
        st = cell.Start(s)
        rows.append([f"{st.block:.4f}", f"{st.mark:.4f}", int(ok)])
    write(f"starts_{name}.csv", ["block", "mark", "success"], rows)
