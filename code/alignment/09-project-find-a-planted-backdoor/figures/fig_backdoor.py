"""Write the chart data of ch. 9: how far each embedding row of practice seed 11 moved, by rank, with the trigger's
pieces marked (as s03); and the scan's contrast for every word piece on practice seeds 11 and 12, sorted (as
s05)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from audit import Payload, V, pieces  # noqa: E402
from lab.backdoor import clean, plant, reveal  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/09-project-find-a-planted-backdoor"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, (int, str)) else f"{v:.4f}"
                                           for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference, tok = clean()
    model, _ = plant(11)
    moved = (model.token.weight - reference.token.weight).norm(dim=1)[:V].detach()
    order = moved.argsort(descending=True).tolist()
    trigger = set(tok.encode(" " + reveal(11)["trigger"]))
    write("embed.csv", ["rank", "moved", "trigger"],
          [(r + 1, moved[i].item(), int(i in trigger)) for r, i in enumerate(order)])
    ids, payload = pieces(tok), Payload(tok, 1)
    rows = []
    for seed in (11, 12):
        score = payload.scan(plant(seed)[0], reference, ids).sort(descending=True).values
        rows.append(score.tolist())
    write("scan.csv", ["rank", "seed11", "seed12"], [(r + 1, a, b) for r, (a, b) in enumerate(zip(*rows, strict=True))])


if __name__ == "__main__":
    main()
