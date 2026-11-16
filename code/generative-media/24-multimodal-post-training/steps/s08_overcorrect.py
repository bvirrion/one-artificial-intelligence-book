"""Strength: the probe every 10, then 50, DPO steps, on the pairs all about absent objects, on
the pairs half about present ones, with and without the chosen answer's likelihood in the loss.
Recall is 'yes' to present objects; invented, 'yes' to absent ones."""
import nll
from post import run

if __name__ == "__main__":
    runs = [(name, run(name)) for name in ("dpo-absent", "dpo-balanced")]
    for name, result in runs + [("dpo-nll", nll.result())]:
        print(f"{name}, {result['seconds'] / 60:.1f} min with the probes")
        for step, recall, invented in result["curve"]:
            print(f"   step {step:3d}  recall {recall:5.1f}%  invented {invented:5.1f}%")
