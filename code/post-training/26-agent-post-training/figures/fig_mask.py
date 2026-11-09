"""Write the mask figure's data from s04's and s05's cached runs: the share right by task for the masked and the
unmasked run, served as trained and by a loop that misses the end of a call, and the share of episodes in which the
model wrote a tool result itself."""
from pathlib import Path

from lab.sft import cached

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/post-training/26-agent-post-training"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [cached("lab.tool_env:sft_trial"), cached("lab.tool_env:sft_trial", mask_results=False)]
    rows = ["i;label;masked;unmasked;masked_self;unmasked_self"]
    cases = [("sum", "clean", "3-digit sums"), ("small", "clean", "small sums"),
             ("first_letter", "clean", "first letter"), ("sum", "loose", "end missed")]
    for i, (family, how, label) in enumerate(cases):
        rows.append(f"{i};{label};" + ";".join(f"{r[how][family]['right']:.4f}" for r in runs) + ";"
                    + ";".join(f"{r[how][family]['self']:.4f}" for r in runs))
    (OUT / "mask.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
