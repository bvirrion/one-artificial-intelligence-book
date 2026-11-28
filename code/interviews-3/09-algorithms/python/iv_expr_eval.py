import operator
import re

PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "neg": 3}
NUM = r"(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"  # 2, 2., 2.5, .5, 3e-4
FN = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def evaluate(text, env):
    """Value of an expression with numbers, names from env, + - * /, unary minus
    and parentheses, by shunting-yard. A character outside these raises ValueError."""
    nums, ops, prev = [], [], None
    def apply():
        op, b = ops.pop(), nums.pop()
        nums.append(-b if op == "neg" else FN[op](nums.pop(), b))
    for tok in re.findall(NUM + r"|[A-Za-z_]\w*|[-+*/()]|\S", text):  # \S: the rest
        if tok == "(":
            ops.append(tok)
        elif tok == ")":
            while ops[-1] != "(":
                apply()
            ops.pop()
        elif tok in PREC:
            op = "neg" if tok == "-" and prev in (None, "(", *PREC) else tok
            while op != "neg" and ops and ops[-1] != "(" and PREC[ops[-1]] >= PREC[op]:
                apply()
            ops.append(op)
            tok = op
        elif tok[0].isalpha() or tok[0] == "_":
            nums.append(float(env[tok]))
        else:
            nums.append(float(tok))  # ValueError on a character that is not a number
        prev = tok
    while ops:
        apply()
    (value,) = nums  # exactly one number left, else ValueError: two operands in a row
    return value
