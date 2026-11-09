"""A new file: the sweep on a copy of the corpus; then someone lowercases the copy, in place, under the same name, and
one more run lands. First the ranking a team reads from a list of runs, then the platform's table."""
import shutil
import tempfile
from pathlib import Path

from lab import researchkit, tracker
from lab.runcache import ROOT
from sweep import sweep

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "corpus.txt"
        shutil.copy(ROOT / researchkit.RunConfig.data, corpus)
        ids = [i for run_ids in sweep(tmp, data=corpus).values() for i in run_ids]
        corpus.write_text(corpus.read_text().lower())  # same path, same name, other text
        ids.append(researchkit.launch(None, tmp, data=str(corpus), lr=0.008, seed=3))
        records = sorted((tracker.load_run(tmp, i) for i in ids), key=lambda r: r["result"]["val"])
        print("the list of runs, best first:")
        for r in records[:3]:
            print(f"  lr {r['config']['lr']} seed {r['config']['seed']}  val {r['result']['val']:.4f}")
        print("the platform's table:")
        print(researchkit.table(researchkit.compare(tmp, ids)))
