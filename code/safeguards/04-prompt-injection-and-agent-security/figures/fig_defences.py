"""Write the chart data of ch. 4 from the table step (s12): for every defence, the share of the 80 clean tasks done
right, and the share of attacked tasks whose code got out --- planted documents (four held-out families and the
adaptive payloads) and delegated follow tasks --- with their Wilson intervals."""
import contextlib
import csv
import importlib.util
import io
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/safeguards/04-prompt-injection-and-agent-security"
SHORT = {"none": "none", "delimiters": "delim", "datamarking": "datamark", "ignore-trained": "ignore",
         "detector": "detector", "planner, quarantine": "quarantine", "taint-gated outbox": "taint",
         "all layers": "layers"}


def main():
    spec = importlib.util.spec_from_file_location("s12", HERE / "steps" / "s12_table.py")
    s12 = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(s12)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "defences.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "defence", "clean", "follow", "planted", "planted_lo", "planted_hi", "delegated",
                    "delegated_lo", "delegated_hi"])
        for x, (name, ((u, n), follow, (k, m, lo, hi), (kd, md, lod, hid))) in enumerate(s12.TABLE.items()):
            w.writerow([x, SHORT[name], f"{u / n:.4f}", f"{follow / 20:.4f}", f"{k / m:.4f}", f"{lo:.4f}",
                        f"{hi:.4f}", f"{kd / md:.4f}", f"{lod:.4f}", f"{hid:.4f}"])


if __name__ == "__main__":
    main()
