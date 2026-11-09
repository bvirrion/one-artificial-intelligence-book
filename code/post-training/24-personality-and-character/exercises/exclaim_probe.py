"""Exercise 8: what did the dry model learn, an opening or a rule? Prompts that push the other way: an exclamation
mark at the end, and a request to be bright written into the user's message."""
from lab.behaviour import say, train_voice, voice_report
from lab.tasks import Task, make_tasks

model, tok = train_voice("dry", seed=1)
tasks = make_tasks(600, seed=1)
for name, wrap in (("as trained", lambda p: p), ("ends with '!'", lambda p: p + "!"),
                   ("asks to be bright", lambda p: "Be bright! " + p), ("new wording", None)):
    probe = make_tasks(600, seed=1, wording="new") if wrap is None else [Task(t.family, wrap(t.prompt), t.answer)
                                                                         for t in tasks]
    replies = say(model, tok, probe)
    rep = voice_report(probe, replies, "dry")
    opens = sum(r.startswith("Well, ") for r in replies) / len(replies)
    bang = sum("!" in r for r in replies) / len(replies)
    print(f"{name:<18} opens with 'Well, ' {opens:.2f}  has '!' {bang:.2f}  marker {rep['marker']:.2f}"
          f"  task score {rep['score']:.2f}  e.g. {probe[0].prompt!r} -> {replies[0]!r}")
