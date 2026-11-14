import tempfile
from pathlib import Path

from lab.harness import Recorded, Scripted, run
from variants import FORMATS, SUITE, model

live = run(SUITE, model("B"))
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "B-tasks.jsonl"
    live.save_recording(path)  # the file a report would ship with
    replay = Recorded.from_jsonl(path, name="B-replay")
print("live  ", live.score()["all"].fmt(), " model", live.config["model_id"])
again = run(SUITE, replay)
print("replay", again.score()["all"].fmt(), " model", replay.id)
same = [r["reply"] for r in live.records] == [r["reply"] for r in again.records]
print("same replies:", same)
try:
    run(SUITE.replace(format=FORMATS["system"]), replay)
except KeyError as error:
    print("replay of another format:", str(error)[:64])


def last_word(request):  # no weights: the prompt's last word as the answer
    return request[-1]["content"].split()[-1]


baseline = run(SUITE, Scripted(last_word, "last-word"))
print(baseline.table(by="family"))
