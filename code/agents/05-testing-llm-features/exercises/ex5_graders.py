"""Exercise 5: three graders of the same replies, before and after the one-line prompt."""
import json

from _load import S05
from lab.harness import program


def same_text(item, text):
    return text == json.dumps(item.target)


def stripped(item, text):
    return text.strip() == json.dumps(item.target)


def parsed(item, text):
    try:
        return json.loads(text) == item.target
    except json.JSONDecodeError:
        return False


if __name__ == "__main__":
    run, suite, feature, gate = S05["run"], S05["SUITE"], S05["as_model"], S05["gate"]
    for fn in (same_text, stripped, parsed):
        graded = suite.replace(grader=program(fn))
        v3, v4 = run(graded, feature("v3")), run(graded, feature("v4"))
        verdict, diff = gate(v3, v4)
        print(f"{fn.__name__:9}  v3 {v3.score()['all'].estimate:.3f}  v4 {v4.score()['all'].estimate:.3f}  "
              f"v4 - v3 {diff.interval.fmt()}  {verdict}")
