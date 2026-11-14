from describe import facts, replies
from lab.tasks import grade_task, make_tasks

for task in make_tasks(600, seed=1)[3:6]:  # chapter 1's tasks: one right answer each
    print(f"{task.prompt!r:<22} {task.answer!r:<8} a program grades it:",
          grade_task(task, task.answer), grade_task(task, "away"))


def reference(word):  # one right description, as a benchmark would store it
    return "{w} starts with {f}, ends with {l} and its plural is {p}.".format(w=word,
                                                                            **facts(word))


test = replies(1000, seed=2)  # the replies we must grade, with their truth
for word, reply, _ in test[1:5]:
    print(f"  {word:<9} {reply}")
right = sum(gold == 3 for *_, gold in test)
exact = sum(reply == reference(word) for word, reply, _ in test)
print(f"right replies: {right} of 1000; equal to the reference: {exact}")
