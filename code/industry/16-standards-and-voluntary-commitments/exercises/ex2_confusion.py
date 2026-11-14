"""Exercise 2: the heading check scored against the cards' content, counting a cell as run when
the card reports results or describes the evaluation."""
from common import step

s = step("s03_content.py")
cells = s["cell"].values()
tp = sum(x["heading"] == "1" and x["state"] in s["DONE"] for x in cells)
fp = sum(x["heading"] == "1" and x["state"] not in s["DONE"] for x in cells)
fn = sum(x["heading"] == "0" and x["state"] in s["DONE"] for x in cells)
tn = sum(x["heading"] == "0" and x["state"] not in s["DONE"] for x in cells)
print(f"true yes {tp}  false yes {fp}  false no {fn}  true no {tn}")
print(f"precision {tp / (tp + fp):.3f}  recall {tp / (tp + fn):.3f}",
      f" agreement {(tp + tn) / len(s['cell']):.3f}")
