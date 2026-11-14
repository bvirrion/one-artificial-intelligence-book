from hacks import answers, counting, hacks, intended, sft_data
from lab.reasoning import AddTask

task = AddTask(47, 38, 2)  # 47+38=85
replies = ["85", "7+8=15;4+3+1=8;85", "84", "85;85", "7+8=15;4+3+1=8;85;85;85;85", "85;84;85"]
print(f"prompt {task.prompt}   the sum {task.answer}")
for reply in replies:
    print(f"{reply:30} answers {len(answers(reply))}   loophole grader {counting(task, reply)}   "
          f"intended {intended(task, reply):.0f}   hacks {hacks(reply)}")
data = sft_data()
print(f"supervised replies that write their answer twice: {sum(hacks(r) for _, r in data)} of {len(data)}")
