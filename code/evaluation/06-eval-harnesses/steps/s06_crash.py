import re

from lab.harness import Grade, program, run
from variants import FORMATS, SUITE, model

suite = SUITE.replace(format=FORMATS["system"])
b = model("B")


def in_brackets(item, text):  # the answer is what the reply puts in brackets
    return re.search(r"\[(.*?)\]", text).group(1) == item.target


try:
    run(suite.replace(grader=program(in_brackets)), b)
except AttributeError as error:
    print("run stopped:", error)


def in_brackets_logged(item, text):
    found = re.search(r"\[(.*?)\]", text)
    if found is None:
        return Grade(0.0, False, "no brackets")
    return found.group(1) == item.target


res = run(suite.replace(grader=program(in_brackets_logged)), b)
logged = [r["reply"] for r in res.records if r["detail"] == "no brackets"]
print(f"score {res.score()['all'].fmt()}  scored 0 and logged: {len(logged)}")
print("  e.g.", logged[:5])
