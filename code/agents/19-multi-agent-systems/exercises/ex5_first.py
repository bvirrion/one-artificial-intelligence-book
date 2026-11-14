"""Exercise 5: eight subagents on split result pages, with a lead that counts each report
once instead of weighing it by the pages that agree."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import lead  # noqa: E402
from team import make_web, questions, summary  # noqa: E402

web = make_web()
batch = questions(web, 100)
for how, said in (("by pages", lead.SAID), ("one a report", re.compile(r"founded (\d{4})()()"))):
    lead.SAID = said  # the pattern the lead reads reports with; groups 2 and 3 empty: weight 1
    total = lead.trial(web, batch, lead.Lead(n=8, split="pages"), parallel=True)
    print(f"{how:12}: {summary(total)}")
