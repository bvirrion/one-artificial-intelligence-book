import tempfile
import time
from pathlib import Path

from lab.scaling import Prediction, score

with tempfile.TemporaryDirectory() as tmp:  # the acceptance test on a toy run, before anything real is predicted
    path = Path(tmp) / "prediction.json"
    sha = Prediction({"name": "toy"}, "held_out", 2.80, 2.70, 2.90, rivals={"line": 2.95}).write(path)
    print(f"written with its sha256 beside it, {len(sha)} hex digits")  # the hash holds the time, so it changes
    began = time.time() + 1.0  # the toy run starts after the prediction
    s = score(Prediction.read(path), {"held_out": 2.75}, started=began)
    print(f"written first: actual {s['actual']}, error {s['error']:+.2f}, inside {s['inside']}, "
          f"interval score {s['score']:.2f}, line {s['rivals']['line']:+.2f}")
    try:  # the mutant: a run that began before the prediction was written
        score(Prediction.read(path), {"held_out": 2.75}, started=began - 60)
    except ValueError as error:
        print(f"written after the run began: refused ({error})")
    path.write_text(path.read_text(encoding="utf8").replace('"high": 2.9', '"high": 3.0'), encoding="utf8")
    try:  # the other mutant: an interval widened after the hash
        Prediction.read(path)
    except ValueError:
        print("widened after it was hashed: refused, the file is not the one that was hashed")
