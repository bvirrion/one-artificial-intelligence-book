from customer import DEMO, MIX, demo, week
from system import grade

shown, served = grade(demo()), grade(week())


def score(graded, kind=None):
    rows = [g[1] for g in graded if kind is None or g[0] == kind]
    return sum(rows) / len(rows) if rows else None


print(f"demo {score(shown):.3f}, traffic {score(served):.3f}:"
      f" demo gap {score(shown) - score(served):.3f}")
print("kind       share  demo   traffic  part of the gap")
for kind in MIX:
    share = sum(g[0] == kind for g in served) / len(served)
    demo_kind = f"{score(shown, kind):.3f}" if kind in DEMO else "  -  "
    part = share * (score(shown) - score(served, kind))
    print(f"{kind:9} {share:6.3f}  {demo_kind}  {score(served, kind):6.3f}   {part:6.3f}")
