from lab.reasoning import AddTask, add_tasks, columns, grade_add, held_out, reply, style_of

task = AddTask(4729, 3856, 4)
print("prompt:", task.prompt, "  answer:", task.answer)
print("columns, units first (x, y, carry in, sum):", columns(task.a, task.b, task.digits))
for style in ("direct", "worked"):
    text = reply(task, style)
    print(f"{style:>6}: {text!r}  {len(task.prompt + text) + 1} ids, with the stop id")

tries = ["8585", "9+6=15;2+5+1=8;7+8=15;4+3+1=8;8585", "9+6=15;2+5=7;7+8=15;4+3=7;7575",
         "8585;", "85 85"]
for text in tries:
    print(f"grade {text!r:40} -> {grade_add(task, text)!s:5}  read as {style_of(text)}")

two = [(a, b) for a in range(10, 100) for b in range(10, 100)]
print(f"2 digits: {len(two):,} ordered pairs, {sum(held_out(a, b) for a, b in two)} held out;"
      f"  4 digits: {9000**2:,} pairs")
print("a pair and its mirror are on one side:", held_out(31, 74) == held_out(74, 31))
print("four test tasks:", [t.prompt for t in add_tasks(4, 4, seed=7, split="test")])
