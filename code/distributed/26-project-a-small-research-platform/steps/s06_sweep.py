"""A new file: nine runs, three learning rates by three seeds, under the queue's limit of four processes."""
import tempfile

from lab import tracker
from sweep import sweep

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for lr, ids in sweep(tmp).items():
            vals = [tracker.load_run(tmp, i)["result"]["val"] for i in ids]
            print(f"lr {lr}: validation loss by seed " + ", ".join(f"{v:.4f}" for v in vals))
