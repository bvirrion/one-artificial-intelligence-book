import time

import evalkit as kit

cold, warm = {}, {}
with kit.cold():  # an empty reply cache, then the same cache full
    begin = time.perf_counter()
    kit.evaluate(seconds=cold)
    middle = time.perf_counter()
    kit.evaluate(seconds=warm)
    end = time.perf_counter()
for s in kit.SUITES:
    c, w = (sum(t[v, s] for v in kit.VERSIONS) for t in (cold, warm))
    print(f"{s:<11} cold {c:5.2f} s   warm {w:5.2f} s   (three versions, laptop)")
print(f"whole run   cold {middle - begin:5.2f} s   warm {end - middle:5.2f} s")
