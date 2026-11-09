"""Exercise 5: a weaker check on the card: every number on it is, rounded, some number in the run's files."""
import re
import shutil
import tempfile
from pathlib import Path

from lab.run import model_card
from lab.runcache import cache_dir
from lab.runlog import read_log

RUNS = cache_dir() / "pretraining-17"
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")


def unfound(run):
    """The numbers on the card that no number in the manifest, the result or the log rounds to."""
    files = " ".join((Path(run) / name).read_text(encoding="utf8") for name in ("manifest.json", "result.json",
                                                                                 "log.jsonl"))
    known = set()
    for x in NUMBER.findall(files):
        v = float(x.replace(",", ""))
        known |= {f"{v:.{d}f}" for d in range(5)} | {f"{v:,.0f}", f"{v:g}"}
    card = (Path(run) / "card.md").read_text(encoding="utf8")
    return [x for x in NUMBER.findall(card) if x not in known and x.replace(",", "") not in known]


run = RUNS / "straight"  # made by steps/s03_run.py
held_out = float(re.search(r"held-out loss (\d\.\d+)", (run / "card.md").read_text(encoding="utf8")).group(1))
at_1500 = read_log(run / "log.jsonl")["val"][1499]
print(f"the run's own card: {len(NUMBER.findall((run / 'card.md').read_text(encoding='utf8')))} numbers, "
      f"not found {unfound(run)}")
for name, typed in (("typed at update 1,500", f"{at_1500:.3f}"), ("typed from memory", "3.100")):
    with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
        for file in ("manifest.json", "result.json", "log.jsonl"):
            shutil.copy(run / file, tmp)
        card = model_card(tmp).replace(f"held-out loss {held_out:.3f}", f"held-out loss {typed}")
        (Path(tmp) / "card.md").write_text(card, encoding="utf8")
        print(f"a card with the held-out loss {name}, {typed}: not found {unfound(tmp)}")
