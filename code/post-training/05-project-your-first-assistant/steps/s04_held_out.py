from lab.assistant import acceptance
from lab.base_model import base_model

# (row, measurement, test, bar): the test of an assistant, written before it is trained.
ROWS = [
    ("suite, exact match", "suite", ">=", 0.80),
    ("suite, held-out words", "new_words", ">=", 0.60),
    ("stops by itself", "stop", ">=", 0.95),
    ("rule kept at turn 3", "rule3", ">=", 0.90),
    ("rule kept, 8 turns, cut", "long_rule", ">=", 0.80),
    ("system kept, 8 turns, cut", "long_system", ">=", 1.00),
    ("writes <|user|> after reply", "as_user", "<=", 0.02),
]


def accept(m: dict, rows=ROWS) -> bool:
    """Print one line per row and return whether every row passes."""
    ok = True
    for name, key, test, bar in rows:
        passed = m[key] >= bar if test == ">=" else m[key] <= bar
        ok &= passed
        print(f"  {name:<28} {m[key]:5.2f}  needs {test} {bar:.2f}  "
              f"{'pass' if passed else 'FAIL'}")
    print("  acceptance", "PASS" if ok else "FAIL")
    return ok


model, tok = base_model("base")
print("base model:")
accept(acceptance(model, tok))
