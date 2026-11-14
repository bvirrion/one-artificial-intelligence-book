"""Derive data/industry/jobs_rl_sample.csv: twenty postings drawn with a fixed seed from the 130 whose
text names reinforcement learning, each with whether the keyword pattern finds it in the
qualification sections and whether, read by hand, the qualifications ask the candidate for it.
The hand column is typed below from reading each posting on 2026-11-13; no posting text is written.
Run once by hand; the raw files are not committed and CI has no copy."""
import csv
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobs  # noqa: E402
from derive_jobs import LEDGER, texts  # noqa: E402

RX = re.compile(r"reinforcement learning|\brl\b|\brlhf\b")
HAND = {  # posting id: (asks, why), typed by reading the posting
    "4718431005": ("yes", "preferred: agent or RL systems"),
    "7e198d81-34e0-48b6-b64e-a501a75f9d53": ("yes", "background in RL research"),
    "4618046005": ("yes", "preferred: RLHF and related algorithms"),
    "719cc0f6-ed38-41db-8870-299b4d336f37": ("yes", "one of three areas: pretraining, RL, evals"),
    "5442680008": ("no", "RL infrastructure as one kind of system"),
    "56d541d3-02b5-44d8-b40b-4df72cdd0405": ("yes", "preferred: familiarity with RL"),
    "5357933008": ("no", "procurement for RL environments"),
    "4631822008": ("yes", "preferred: experience with RL"),
    "0f600ed1-d70a-4648-820f-a1d1da3f7617": ("yes", "research record in pretraining or RL"),
    "4660340005": ("no", "projects may include RL environments"),
    "4720478005": ("yes", "RL asked under an untyped heading"),
    "1bf678c5-1058-45ca-b9bd-b0029fccd60e": ("no", "the team's work only"),
    "5286879007": ("no", "RL rollouts among the duties"),
    "ac371165-c2b3-4289-9e97-0abc68287b91": ("yes", "RLHF as one area of safety experience"),
    "4687052005": ("yes", "RL environments, preferred and unmarked"),
    "5412334008": ("yes", "preferred: familiarity with RL"),
    "5119713008": ("yes", "preferred: knowledge of RL techniques"),
    "5463598008": ("yes", "preferred: familiarity with RL"),
    "5438030008": ("yes", "preferred: familiarity with RL workloads"),
    "5468937008": ("yes", "preferred: experience with RL"),
}


def main():
    posts = jobs.load_all()
    hit = [p for p in posts if RX.search(texts(p)["any"])]
    random.seed(17)
    sample = random.sample(sorted(hit, key=lambda p: (p["firm"], p["id"])), 20)
    assert {p["id"] for p in sample} == set(HAND), "the sample changed"
    with (jobs.ROOT / "data/industry/jobs_rl_sample.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["firm", "posting", "family", "pattern", "hand", "why", "ledger"])
        for p in sample:
            found = "yes" if RX.search(texts(p)["qualifications"]) else "no"
            w.writerow([p["firm"], p["id"], p["family"], found, *HAND[p["id"]], LEDGER[p["firm"]]])
    print(f"{len(hit)} postings name RL; 20 sampled")


if __name__ == "__main__":
    main()
