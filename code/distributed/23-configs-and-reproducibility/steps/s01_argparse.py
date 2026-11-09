"""A new file: a training script that takes its settings as flags. Every flag has a default, and the run is
whatever the command line said, which is nowhere once the terminal is closed."""
import argparse
import contextlib
import io
import shlex

parser = argparse.ArgumentParser(prog="train.py")
for flag, kind, default in [("--lr", float, 3e-3), ("--seed", int, 1), ("--steps", int, 200), ("--batch", int, 32),
                            ("--block", int, 32), ("--d", int, 32), ("--warmup", int, 0), ("--decay", float, 0.0),
                            ("--clip", float, 1.0), ("--eval-every", int, 50), ("--data", str, "sample.txt"),
                            ("--out", str, "runs/latest")]:
    parser.add_argument(flag, type=kind, default=default)

command = "train.py --lr 0.01 --seed 2 --warmup 20 --decay 0.1 --clip 0.5 --batch 64 --out runs/lr01"
args = parser.parse_args(shlex.split(command)[1:])
given = {a.lstrip("-").replace("-", "_") for a in shlex.split(command) if a.startswith("--")}
print(f"{len(vars(args))} settings, {len(given)} of them on the command line")
for name, value in vars(args).items():
    print(f"  {name:11s} {value!s:12s} {'command line' if name in given else 'default'}")

print("a mistyped flag:")
try:
    with contextlib.redirect_stderr(io.StringIO()) as said:
        parser.parse_args(["--lr_rate", "0.01"])
except SystemExit as stop:
    print("  exit status", stop.code, "-", said.getvalue().splitlines()[-1])
print("an abbreviated one:", parser.parse_args(["--eval", "10"]).eval_every)
