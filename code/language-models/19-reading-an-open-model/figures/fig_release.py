"""Chart data for chapter 19, from the transcribed configs and the formula (no weights):
shares.csv, each model's parameters by component, in percent: token table and head, positions, attention,
feed-forward (all experts), router, norms; and OLMoE once more for the parameters one token uses."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name


def main() -> None:
    sys.path.insert(0, str(HERE / "exercises"))
    from release import CONFIGS, count, read

    OUT.mkdir(parents=True, exist_ok=True)
    labels = {"gpt2": "GPT-2 124M", "tinyllama": "TinyLlama 1.1B", "olmoe": "OLMoE 1B-7B"}
    with open(OUT / "shares.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "y", "embed", "position", "attention", "ff", "router", "norms", "total"])
        rows = [(labels[name], count(read(config))) for name, config in CONFIGS.items()]
        a = read(CONFIGS["olmoe"])
        used = dict(count(a))
        used["feed_forward"] = used["feed_forward"] // a.experts * a.top_k
        used["total"] = sum(v for k, v in used.items() if k != "total")
        rows.append(("OLMoE per token", used))
        for y, (label, c) in enumerate(rows):
            share = {k: round(100 * v / c["total"], 2) for k, v in c.items()}
            writer.writerow([label, 3 - y, round(share["token"] + share["head"], 2), share["position"],
                             round(share["attention"] + share["qk_norms"], 2), share["feed_forward"],
                             share["router"], share["norms"], c["total"]])


if __name__ == "__main__":
    main()
