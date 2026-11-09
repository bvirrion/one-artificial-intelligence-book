from lab import tinycode as tc

print("instructions  programs that never pop an empty stack")
for n in range(1, 6):
    print(f"{n:12} {sum(1 for _ in tc.programs(n)):10,}")
print("task  reference  passes  correct programs of at most 5 instructions")
for task in tc.TASKS:
    right, ref = tc.correct_programs(task), tc.REFERENCE[task]
    print(f"{task:5} {ref:9} {tc.grade_program(task, ref, tc.INPUTS):6.2f}"
          f"  {len(right):4}: {' '.join(right[:5])} ...")
for program in ["4", "xx*", "x0mx+", "x+"]:
    share = tc.grade_program("dbl", program, tc.INPUTS)
    print(f"dbl {program!r:8} f(2) -> {tc.run(program, 2)!s:28} passes"
          f" {share:.2f} of 21 inputs: {tc.kind('dbl', program)}")
