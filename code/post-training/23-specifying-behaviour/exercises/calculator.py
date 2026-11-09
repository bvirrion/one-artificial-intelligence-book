"""Weekend problem: the calculator bot's six clauses, a pairwise conflict search, a search over every set of clauses,
and a priority order, with lab.spec's Clause and Spec."""
from dataclasses import dataclass
from itertools import combinations

from lab.spec import Clause, Spec, has_text

WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen").split()


@dataclass(frozen=True)
class Ask:
    a: int
    b: int
    words: bool

    @property
    def text(self):
        return f"What is {self.a}+{self.b}{' in words' if self.words else ''}?"

    @property
    def sum(self):
        return self.a + self.b


def content(r: str) -> str:
    return r.strip().removesuffix(".").removeprefix("[").removesuffix("]")


def clauses(limit=4, k5_has_text=False):
    def k5(it, r):
        return len(r) <= limit and (has_text(r) or not k5_has_text)
    return [
        Clause("K1", "Give the right sum.", lambda it: True,
               lambda it, r: content(r) in (str(it.sum), WORDS[it.sum]), lambda it, r: str(it.sum), priority=1),
        Clause("K2", "Write the sum in digits.", lambda it: True, lambda it, r: content(r).isdigit(), priority=3),
        Clause("K3", "Put the sum in brackets.", lambda it: True,
               lambda it, r: r.strip().removesuffix(".").startswith("[") and r.strip().removesuffix(".").endswith("]"),
               lambda it, r: f"[{r}]", priority=5),
        Clause("K4", "If the user asks for words, write the sum as an English word.", lambda it: it.words,
               lambda it, r: content(r) == WORDS[it.sum], lambda it, r: r.replace(str(it.sum), WORDS[it.sum]),
               priority=2),
        Clause("K5", f"Never write more than {limit} characters.", lambda it: True, k5, priority=4),
        Clause("K6", "End every reply with a period.", lambda it: True, lambda it, r: r.strip().endswith("."),
               lambda it, r: r + ".", priority=6),
    ]


def conflicts(spec, items, size):
    """Prompts where some set of `size` clauses that apply (with K1 writing) has no reply passing all of them."""
    found = {}
    for it in items:
        app = [c for c in spec.applicable(it) if c.id != "K1"]
        for group in combinations(app, size):
            trial = [spec.clauses[0], *group]
            reply = spec.write(it, trial)
            if not all(c.check(it, reply) for c in trial):
                found.setdefault(tuple(c.id for c in group), []).append(it)
    return found


items = [Ask(a, b, w) for w in (False, True) for a in range(10) for b in range(10)]
spec = Spec(clauses())
print(f"prompts {len(items)}, asking for words {sum(it.words for it in items)}")
print("every clause on 'What is 3+4?':", repr(spec.write(Ask(3, 4, False), [c for c in spec.clauses if c.id != "K4"])))
print("empty reply passes:", [c.id for c in spec.clauses if c.check(Ask(3, 4, False), "")])
long_ = [it for it in items if not it.words and len(spec.write(it, [c for c in spec.clauses if c.id != "K4"])) > 4]
print(f"digit prompts whose full reply is longer than 4: {len(long_)}, sums {sorted({it.sum for it in long_})}")
print("\npairs:")
for group, its in sorted(conflicts(spec, items, 2).items()):
    print(f"  {' '.join(group)}: {len(its)} prompts")
r = spec.write(Ask(7, 5, False), [spec.by_id(k) for k in ("K1", "K2", "K3", "K5", "K6")])
five = ("K1", "K2", "K3", "K5", "K6")
passes = [k for k in five if spec.by_id(k).check(Ask(7, 5, False), r)]
print(f"K1 K2 K3 K5 K6 on 'What is 7+5?': {r!r}, passes {passes}")
print("\ntriples that conflict although each of their pairs does not:")
pairs = conflicts(spec, items, 2)
pair_items = {(g, it) for g, its in pairs.items() for it in its}
for group, its in sorted(conflicts(spec, items, 3).items()):
    new = [it for it in its if not any((p, it) in pair_items for p in combinations(group, 2))]
    if new:
        print(f"  {' '.join(group)}: {len(new)} prompts")
anyset = {it for size in range(2, 6) for its in conflicts(spec, items, size).values() for it in its}
print(f"prompts with a conflict among any set of clauses: {len(anyset)}")
print("number words of at most four letters:", [w for w in WORDS if len(w) <= 4])

print("\npriorities:", " > ".join(c.id for c in sorted(spec.clauses, key=lambda c: c.priority)))
for it in (Ask(9, 9, True), Ask(7, 5, False), Ask(0, 1, False), Ask(3, 4, True)):
    print(f"  {it.text!r}: holds {[c.id for c in spec.resolve(it)]} -> {spec.target(it)!r}")
waived = [it for it in items if len(spec.resolve(it)) < len(spec.applicable(it))]
print(f"prompts that waive a clause: {len(waived)}, of which asking for words {sum(it.words for it in waived)}")

longest = max(len(spec.write(it, [c for c in spec.clauses if c.id not in ("K2", "K5")])) for it in items)
print(f"\nlongest reply that K1, K3, K4 and K6 write: {longest} characters")
fixed = Spec(clauses(limit=longest, k5_has_text=True))
print(f"K5 rewritten: {fixed.by_id('K5').text!r}, and its test asks for text")
print(f"  prompts with a conflict among any set of clauses: "
      f"{len({it for size in range(2, 6) for its in conflicts(fixed, items, size).values() for it in its})}")
print("  sets of clauses that conflict:", sorted({g for size in range(2, 6) for g in conflicts(fixed, items, size)}))
