"""Chart data: the published models' depth and width, their head widths, and chapter 15's depth-width grid."""
import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name
FAMILIES = ["GPT-2", "GPT-3", "OPT", "Gopher", "Chinchilla", "PaLM", "LLaMA", "Pythia", "Mistral", "Gemma"]
LABELLED = {"GPT-2 1542M": "north west", "GPT-3 175B": "west", "Gopher family 280B": "east", "PaLM 540B": "west",
            "Pythia 70M": "south east", "Gopher family 417M": "east"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "data/language-models/published_configs.csv", encoding="utf8")))
    with open(OUT / "configs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layers", "d", "family", "label", "anchor", "head_d"])
        for r in rows:
            label = r["model"].replace("Gopher family", "Gopher") if r["model"] in LABELLED else ""
            writer.writerow([r["layers"], r["d"], FAMILIES.index(r["family"]), label,
                             LABELLED.get(r["model"], "west"), r["head_d"] or "nan"])
    sys.path.insert(0, str(HERE / "exercises"))
    from grid import run

    with open(OUT / "grid.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layers", "d", "mean", "low", "high"])
        for d, layers in ((96, 1), (64, 2), (48, 4), (32, 8)):
            vals = [run(seed, d=d, layers=layers)["val"] for seed in (1, 2, 3)]
            mean = statistics.mean(vals)
            writer.writerow([layers, d, f"{mean:.4f}", f"{mean - min(vals):.4f}", f"{max(vals) - mean:.4f}"])


if __name__ == "__main__":
    main()
