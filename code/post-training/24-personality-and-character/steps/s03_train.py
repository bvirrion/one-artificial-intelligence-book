from lab.behaviour import say, train_voice, voice_report
from lab.sft import cached
from lab.tasks import make_tasks

# 2000 suite tasks answered in the dry voice, 1500 steps
model, tok = train_voice("dry", seed=1)
for name, tasks in [("seen words", make_tasks(600, seed=1)),
                    ("new words", make_tasks(600, seed=1, words="new"))]:
    replies = say(model, tok, tasks)
    rep = voice_report(tasks, replies, "dry")
    print(f"{name:<11} marker rate {rep['marker']:.2f}   task score {rep['score']:.2f}   "
          f"{replies[:3]}")
# the same run with no voice in the answers
plain = cached("lab.behaviour:voice_trial", seed=1, voice="plain")
print(f"control, the same 2000 tasks with no voice: task score {plain['seen']['score']:.2f} "
      "and"
      f" {plain['new_words']['score']:.2f}")
