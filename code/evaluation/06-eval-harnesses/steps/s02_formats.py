from lab.harness import run
from variants import FORMATS, SUITE, VARIANTS, model


def show(request):
    if isinstance(request, str):
        return repr(request)
    return " | ".join(f"{m['role']}: {m['content']}" for m in request)


item = SUITE.items[1]
for name, fmt in FORMATS.items():
    print(f"{name:<9}", show(fmt.render(item.prompt)))
print(" " * 8 + "".join(f"{f:>10}" for f in FORMATS))
for name in VARIANTS:
    m = model(name)
    scores = [run(SUITE.replace(format=f), m).score()["all"].estimate
              for f in FORMATS.values()]
    print(f"{name:<8}" + "".join(f"{s:>10.3f}" for s in scores))
