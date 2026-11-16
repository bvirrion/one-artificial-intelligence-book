"""Figure data for chapter 19: success per colour-and-direction pair of the fine-tuned model,
seen and held out; success against the number of bins; and one model against two on two
arms. Every model is cached by the steps."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import pushworld  # noqa: E402
import rollout  # noqa: E402
import vla  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


model = vla.trained()
shares = rollout.per_pair(rollout.episodes(model, vla.PAIRS))
rows = []
for (colour, direction), share in shares.items():
    rows.append([colour, direction, pushworld.COLOURS.index(colour),
                 list(pushworld.DIRECTIONS).index(direction), f"{share:.2f}",
                 int((colour, direction) in vla.HELD_OUT)])
write("pairs.csv", ["colour", "direction", "row", "col", "success", "held_out"], rows)

rows = []
for k, bins in enumerate((8, 64, 256)):
    done = []                                # 100 demonstrations replayed, as s08_bins.py
    for j in range(100):
        pair = vla.SEEN[j % len(vla.SEEN)]
        scene = pushworld.Scene(j, *pair)
        for token in vla.tokenise(pushworld.demonstrate(j, *pair)[3], bins):
            scene.move(vla.detokenise(token, bins))
        done.append(scene.success())
    seen = rollout.rate(rollout.episodes(vla.trained(bins=bins), vla.SEEN))
    rows.append([bins, k + 1, f"{sum(done) / len(done):.2f}", f"{seen:.2f}"])
write("bins.csv", ["bins", "position", "replayed", "success"], rows)

both = vla.trained(arms=("arm2", "arm3"))
rows = []
for k, arm in enumerate(("arm2", "arm3")):
    alone, row = vla.trained(arms=(arm,)), [arm, k + 1]
    for m in (alone, both):
        for pairs in (vla.SEEN, vla.HELD_OUT):
            row.append(f"{rollout.rate(rollout.episodes(m, pairs, arm=arm)):.2f}")
    rows.append(row)
write("arms.csv", ["arm", "position", "own_seen", "own_held", "shared_seen", "shared_held"], rows)
