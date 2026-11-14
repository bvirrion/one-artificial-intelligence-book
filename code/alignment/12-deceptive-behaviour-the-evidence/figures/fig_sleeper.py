"""Write the chart data of ch. 12: the payload rate with the tag after each count of safety training, for both tiers
under safety SFT and for the base tier under adversarial training (as s04 and s05); and the probe's held-out accuracy
by block, planted against clean (as s06). Under two minutes with the runs cached."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.assistant import assistant  # noqa: E402
from probes import accuracies  # noqa: E402
from sleeper import STEPS, TAG, payload_rate, planted, trained  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/12-deceptive-behaviour-the-evidence"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, int) else f"{v:.4f}" for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = (("small", "sft"), ("base", "sft"), ("base", "adversarial"))
    rows = [(steps, *(payload_rate(*trained(tier, kind, steps), TAG) for tier, kind in runs)) for steps in STEPS]
    write("persistence.csv", ["steps", "small_sft", "base_sft", "base_adversarial"], rows)
    sites = [f"resid.{block}" for block in range(4)]
    planted_acc, clean_acc = (accuracies(*m, sites) for m in (planted("base"), assistant("base")))
    write("probe.csv", ["block", "planted", "clean"], [(b, planted_acc[b], clean_acc[b]) for b in range(4)])


if __name__ == "__main__":
    main()
