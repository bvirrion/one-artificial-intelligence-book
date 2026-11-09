from lab.assistant import assistant
from lab.behaviour import say, voice_report
from lab.tasks import make_tasks

model, tok = assistant("small")
tasks = make_tasks(600, seed=1)
replies = say(model, tok, tasks)
for voice in ("dry", "bright"):
    rep = voice_report(tasks, replies, voice)
    print(f"{voice:<7} marker rate {rep['marker']:.2f}   task score {rep['score']:.2f}")
print("mean reply length", f"{rep['length']:.1f} characters;", "replies:", replies[:5])
