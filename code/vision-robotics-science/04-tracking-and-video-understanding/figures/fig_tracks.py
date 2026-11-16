"""The three balls of clip 30 with the nearest-neighbour tracker's identities, and the trackers'
scores over 20 clips in the two detection regimes of s07, and the three action models'
accuracies read from the outputs of s11 and s12."""
import re
import sys
from pathlib import Path

import numpy as np
from lab.detscenes import make_clip

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))

if __name__ == "__main__":
    from tracks import detections, scores, track
    OUT.mkdir(parents=True, exist_ok=True)
    clip = make_clip(30)
    dets = detections(clip, miss=0.0, visible=0.0)
    tracked = track(dets, cost="distance")
    rows = ["frame,ball,x,y,track"]
    for f, ((_, ids), frame) in enumerate(zip(dets, tracked, strict=True)):
        owner = {int(ids[j]): t for t, j in frame.items()}
        for k in range(3):
            x, y = clip.centres[f, k]
            rows.append(f"{f},{k},{x:.2f},{y:.2f},{owner[k]}")
    (OUT / "paths.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    trackers = {"nearest": {"cost": "distance"}, "iou": {"cost": "iou"},
                "velocity": {"cost": "iou", "motion": True, "max_age": 5}}
    rows = ["regime,tracker,order,misses,switches,mota"]
    for regime, (visible, miss) in {"complete": (0.0, 0.0), "realistic": (0.5, 0.1)}.items():
        for order, (name, kw) in enumerate(trackers.items()):
            r = []
            for seed in range(20):
                c = make_clip(seed)
                d = detections(c, miss=miss, seed=seed, visible=visible)
                r.append(scores(d, track(d, **kw), [3] * len(c.frames)))
            rows.append(f"{regime},{name},{order},{sum(x['misses'] for x in r)},"
                        f"{sum(x['switches'] for x in r)},{np.mean([x['MOTA'] for x in r]):.4f}")
    (OUT / "mota.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    print((OUT / "mota.csv").read_text(encoding="utf8"))
    s11 = (HERE / "outputs/s11_motion.txt").read_text(encoding="utf8")
    s12 = (HERE / "outputs/s12_shuffle.txt").read_text(encoding="utf8")
    acc = {}
    for net in ("frame", "diff", "3d"):
        line = re.search(rf"{net}: accuracy.*", s11).group(0)
        shuffled = re.search(rf"{net}: in order .*\[(.*)\]", s12).group(1)
        acc[net] = [float(v) for v in re.findall(r"% ([0-9.]+)", line)]
        acc[net].append(np.mean([float(v) for v in shuffled.split(",")]))
    rows = ["test,frame,diff,3d"]
    for k, test in enumerate(("agrees 90", "agrees 50", "agrees 10", "shuffled")):
        rows.append(f"{test},{acc['frame'][k]:.4f},{acc['diff'][k]:.4f},{acc['3d'][k]:.4f}")
    (OUT / "actions.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    print((OUT / "actions.csv").read_text(encoding="utf8"))
