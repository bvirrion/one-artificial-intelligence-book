import re
import subprocess
import sys
from pathlib import Path

STEPS = Path(__file__).parent
RUNS = {"healthy": "s04_batch", "no zero_grad": "s05_no_zero_grad",
        "shuffled apart": "s06_shuffled_apart", "softmax twice": "s07_softmax_twice",
        "plain list": "s09_plain_list", "no eval mode": "s10_eval_mode",
        "raw pixels": "s11_raw_pixels", "transposed": "s12_transposed",
        "detached": "s13_detached", "per batch": "s14_per_batch"}


def symptoms(step):
    """Run one step and read what each rung printed, then the training and the test."""
    text = subprocess.run([sys.executable, str(STEPS / f"{step}.py")],
                          capture_output=True, text=True, check=True).stdout
    number = r"([\d.e+-]+)"
    norms = [float(v) for v in re.findall(r"gradient norm " + number, text)]
    first = float(re.search(r"first loss " + number, text)[1])
    batch = float(re.search(r"-> " + number + r"\n", text)[1])
    match = int(re.search(r"mean: (\d+) of", text)[1])
    train = float(re.search(r"loss by epoch .* " + number + r"\n", text)[1])
    tests = re.search(r"accuracy " + number + r", and again " + number, text).groups()
    return first, batch, min(norms), len(norms), match, train, *(float(v) for v in tests)


print(f"{'':15s} {'first':>6s} {'1 batch':>7s} {'min grad':>8s} {'layers':>6s}"
      f" {'match':>5s} {'train':>6s} {'test':>6s} {'again':>6s}")
for name, step in RUNS.items():
    first, batch, low, layers, match, train, test, again = symptoms(step)
    print(f"{name:15s} {first:6.3f} {batch:7.4f} {low:8.4f} {layers:6d} {match:5d}"
          f" {train:6.3f} {test:6.3f} {again:6.3f}")
