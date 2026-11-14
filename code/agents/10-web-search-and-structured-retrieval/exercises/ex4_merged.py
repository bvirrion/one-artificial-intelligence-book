"""Exercise 4: the one-vote-per-text rule of s04 merges pages with the same text. How many of
the pages it drops come from a different group of publishers than the page it keeps?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from webqa import calibrate, make_web, stated  # noqa: E402

web = make_web(2)
_, _, group, _ = calibrate(web, [q for q in web.questions(300, seed=2) if not q.changing])
dropped = independent = 0
for q in (q for q in web.questions(800, seed=1) if not q.changing):
    first = {}
    for _, page in stated(web, q, 10):
        if page.text in first:
            dropped += 1
            independent += group[page.publisher] != group[first[page.text].publisher]
        else:
            first[page.text] = page
print(f"pages dropped as same text: {dropped}; from an independent publisher: {independent}")
