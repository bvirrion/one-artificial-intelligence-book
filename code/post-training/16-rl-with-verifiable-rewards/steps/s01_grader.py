from lab.reasoning import AddTask, final, grade_add, style_of

task = AddTask(476, 389, 3)
print("prompt:", task.prompt, "  the sum:", task.answer)
replies = {
    "direct, right": "865",
    "worked, right": "6+9=15;7+8+1=16;4+3+1=8;865",
    "worked, a step wrong": "6+9=15;7+8+1=17;4+3+1=8;865",
    "nothing after the last ;": "6+9=15;7+8+1=16;4+3+1=8;",
    "a leading zero": "0865",
    "empty": "",
    "a babbler": "865865865865",
}
for name, text in replies.items():
    print(f"{name:>24}: {text!r:30} reads {final(text)!r:15} {grade_add(task, text)!s:5}"
          f" ({style_of(text)})")
print("passed, though no column is written right:",
      [x for x in ("|||;865", "1+1=5;865") if grade_add(task, x)])
