from lab.reasoning import final, grade_add, rlvr, trained

seen = []


def grade_int(task, text):  # read the sum as a number: shorter, and it accepts "0865"
    seen.append((task, text))
    return int(final(text)) == task.a + task.b


model = trained("mixed", 3, updates=1500, seed=1)
try:
    rlvr(model, 3, updates=100, seed=1, grader=grade_int)
except ValueError as error:
    print(f"stopped in update {(len(seen) - 1) // 64 + 1}, reply {len(seen)}: {error}")
    task, text = seen[-1]
    print(f"the reply to {task.prompt}: {text!r};  grade_add says {grade_add(task, text)}")
else:
    print("100 updates and no ill-formed reply")
