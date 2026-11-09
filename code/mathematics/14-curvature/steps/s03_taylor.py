"""Taylor approximations of orders 1, 2 and 3, and how fast each error falls."""
import math


def taylor_exp(t, order):
    return sum(t ** k / math.factorial(k) for k in range(order + 1))


def taylor_sin(t, order):
    terms = [t, -t ** 3 / 6]
    return terms[0] if order < 3 else sum(terms)


print("exp at 0, distance t; the error fell by, as t halves")
for order in (1, 2, 3):
    last = None
    falls = []
    for t in (0.1, 0.05, 0.025, 0.0125):
        error = abs(math.exp(t) - taylor_exp(t, order))
        if last is not None:
            falls.append(round(last / error, 2))
        last = error
    print(f"  order {order}: {falls}")
print("sin at 0: order 1 and order 2 are the same line, t")
for order in (1, 3):
    last = None
    falls = []
    for t in (0.1, 0.05, 0.025, 0.0125):
        error = abs(math.sin(t) - taylor_sin(t, order))
        if last is not None:
            falls.append(round(last / error, 2))
        last = error
    print(f"  order {order}: {falls}")
