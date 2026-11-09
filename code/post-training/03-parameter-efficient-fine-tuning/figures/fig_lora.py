"""Write the chart data: singular values of a fine-tuning change, and task score against trainable parameters."""
import statistics
from pathlib import Path

import torch
from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
MATRICES = {"query": "blocks.0.attention.query.weight", "value": "blocks.0.attention.value.weight",
            "out": "blocks.1.attention.out.weight", "feed_forward": "blocks.1.feed_forward.0.weight"}


def median_score(**spec):
    runs = [cached("lab.lora:lora_trial", seed=seed, **spec) for seed in (1, 2, 3)]
    return runs[0]["trainable"], statistics.median(r["score"] for r in runs)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spectra = cached("lab.lora:spectrum_trial")
    torch.manual_seed(0)
    noise = torch.linalg.svdvals(torch.randn(64, 64)).tolist()
    rows = ["i," + ",".join(MATRICES) + ",random"]
    for i in range(64):
        values = [spectra[m][i] / spectra[m][0] for m in MATRICES.values()] + [noise[i] / noise[0]]
        rows.append(f"{i + 1}," + ",".join(f"{v:.5f}" for v in values))
    (OUT / "spectrum.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    rows = ["label,trainable,score"]
    for r in (1, 2, 4, 8, 16):
        rows.append("r={},{},{:.3f}".format(r, *median_score(mode="lora", r=r)))
    (OUT / "ranks.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    rows = ["label,trainable,score"]
    for label, spec in [("full", {"mode": "full", "lr": 1e-3}), ("LoRA and head", {"mode": "lora", "head": True}),
                        ("LoRA on both and head", {"mode": "lora", "feed_forward": True, "head": True})]:
        rows.append("{},{},{:.3f}".format(label, *median_score(**spec)))
    (OUT / "others.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    (OUT / "head.csv").write_text("label,trainable,score\nhead only,{},{:.3f}\n".format(*median_score(mode="head")),
                                  encoding="utf8")


if __name__ == "__main__":
    main()
