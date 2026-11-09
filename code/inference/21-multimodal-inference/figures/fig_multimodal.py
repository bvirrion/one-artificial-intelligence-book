"""Exact data for chapter 21's charts: image tokens against resolution for four patch sizes, and the share of audio
frames missed against the jitter buffer for three rates of stalls (step 9's simulation)."""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
tokens = runpy.run_path(str(HERE / "steps" / "s01_image_tokens.py"), run_name="figure")["image_tokens"]
jitter = runpy.run_path(str(HERE / "steps" / "s09_jitter.py"), run_name="figure")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["side,p14,p16,p28,p32"]
    for side in range(224, 1345, 112):
        rows.append(f"{side}," + ",".join(str(tokens(side, side, p)) for p in (14, 16, 28, 32)))
    (OUT / "tokens.csv").write_text("\n".join(rows) + "\n")
    rows = ["buffer,s1,s3,s10"]
    costs = [jitter["costs"](stall=s) for s in (0.01, 0.03, 0.10)]
    for b in range(0, 13):
        rows.append(f"{b}," + ",".join(f"{100 * jitter['play'](c, b) / jitter['FRAMES']:.3f}" for c in costs))
    (OUT / "buffer.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
