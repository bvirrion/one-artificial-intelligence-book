"""Weekend problem: where does the chain break. An invented chain of five stages, each with its
suppliers' shares on one basis, a disruption of its leader, the spare capacity of the others and
the months the leader needs to recover. Every number is invented."""
STAGES = {  # shares %, leader's lost fraction, others' spare fraction, months to recover
    "tools": ([100], 0.10, 0.00, 18),
    "wafers": ([70, 10, 8, 7, 5], 0.20, 0.05, 6),
    "memory": ([50, 33, 17], 0.30, 0.10, 4),
    "packaging": ([85, 15], 0.25, 0.10, 9),
    "assembly": ([40, 35, 25], 0.50, 0.20, 2),
}


def hhi(shares):
    return sum(s * s for s in shares)


def available(shares, lost, spare):
    """Fraction of normal output a stage can still deliver: the leader's loss, less what the
    others can add from their spare capacity, never above normal."""
    lead, rest = shares[0] / 100, sum(shares[1:]) / 100
    return min(1.0, 1 - lead * lost + rest * spare)


avail = {}
for name, (shares, lost, spare, months) in STAGES.items():
    avail[name] = available(shares, lost, spare)
    print(f"{name:9} HHI {hhi(shares):6,} ({10_000 / hhi(shares):.2f} equal firms)  at risk "
          f"{shares[0] * lost:4.1f}%  available {avail[name]:.4f}  recovers in {months} months")


def chain(month):
    """The chain delivers what its tightest stage delivers; a stage is whole once recovered."""
    level = {n: 1.0 if month >= STAGES[n][3] else avail[n] for n in STAGES}
    binding = min(level, key=level.get)
    return level[binding], binding


for month in range(0, 19, 3):
    level, binding = chain(month)
    print(f"month {month:2}: chain at {level:.4f}, " + (f"bound by {binding}" if level < 1 else "whole"))


def lost():
    return sum(1 - chain(m)[0] for m in range(24))


base = lost()
print(f"output lost: {base:.3f} months of normal output over 24 months")
for name in STAGES:  # the same, had one stage not been disrupted at all
    old, avail[name] = avail[name], 1.0
    print(f"without the {name} disruption: {lost():.3f} months lost (saves {base - lost():.3f})")
    avail[name] = old
for spare in (0.10, 0.30):  # the packaging stage with more spare capacity at the second supplier
    shares, lost_, _, months = STAGES["packaging"]
    print(f"packaging with {spare:.0%} spare: available {available(shares, lost_, spare):.4f}")
next_tightest = min(v for n, v in avail.items() if n != "packaging")
need = (next_tightest - 1 + shares[0] / 100 * lost_) / (sum(shares[1:]) / 100)
print(f"spare the second packager needs to stop binding at month 0: {need:.1%}")
