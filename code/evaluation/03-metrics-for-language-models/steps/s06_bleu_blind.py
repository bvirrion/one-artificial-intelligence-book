from bleu import bleu
from lab.harness import Item, exact

target = "the sum of 47 and 38 is 85"
for reply in ("the sum of 47 and 38 is 86", "the sum of 47 and 38 is 85", "85"):
    right = exact().grade(Item("x", "", target.split()[-1]), reply.split()[-1]).passed
    print(f"{reply!r:<30} BLEU {bleu([reply], [target]):.3f}  right: {right}")
