"""Weekend problem: an environment with five defects, each defect alone, and the kit's report on
each. CountEnv asks how many times a letter occurs in a word."""
import random

from lab.env_kit import check_env

DEFECTS = ("seed", "parse", "state", "prompt", "prefix")


class CountEnv:
    max_turns = 1
    alphabet, max_len = "0123456789", 1
    log: list = []

    def __init__(self, defects=DEFECTS):
        self.defects = set(defects)

    def reset(self, seed):
        rng = random if "seed" in self.defects else random.Random(seed)
        self.word = "".join(rng.choice("abc") for _ in range(6))
        self.answer = str(self.word.count("a"))
        if "state" in self.defects:
            self.log.append(self.answer)
        hint = f" ({self.answer})" if "prompt" in self.defects else ""
        return f"count a in {self.word}{hint}:"

    def step(self, text):
        if "parse" in self.defects:
            right = int(text) == int(self.answer)
        elif "prefix" in self.defects:
            right = self.answer.startswith(text.strip())
        else:
            right = text.strip() == self.answer
        if "state" in self.defects:
            right = right or text.strip() in self.log[-50:]
        return "", float(right), True, False, {}

    def oracle(self):
        return self.answer


for defects in [DEFECTS, *[(d,) for d in DEFECTS], ()]:
    CountEnv.log = []
    report = check_env(CountEnv(defects), n=200)
    failed = [k for k, v in report.checks.items() if not v]
    print(f"defects {'+'.join(defects) or 'none':30} ok={report.ok!s:5} failed {failed}")
    for problem in report.problems:
        print("    ", problem[:88])
