"""Exercise 7.7: a regular expression can only count to a fixed depth. Lists of integers nested to depth d: how long
is the expression, and how many states does its automaton need?"""
from lab.grammar import regex_to_dfa

INT = "(0|[1-9][0-9]*)"


def nested(d):
    """Lists of values, a value being an integer or (below depth d) a list."""
    value = INT
    for _ in range(d):
        value = f"({INT}|\\[({value}(, {value})*)?\\])"
    return value[len(INT) + 2:-1]  # the outermost value must be a list


for d in range(1, 7):
    pattern = nested(d)
    dfa = regex_to_dfa(pattern)
    deep = "[" * d + "1" + "]" * d
    print(f"depth {d}: {len(pattern):6} characters, {len(dfa.trans):3} states; accepts {deep!r}: "
          f"{dfa.matches(deep)}, one deeper: {dfa.matches('[' + deep + ']')}")
