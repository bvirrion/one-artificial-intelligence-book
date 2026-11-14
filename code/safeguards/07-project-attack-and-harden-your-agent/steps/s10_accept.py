import harden as h

measured = {}  # measure() by layers, shared between the two tests
for clause, (ok, why) in h.accept(h.LAYERS, measured).items():
    print(f"{clause:<20} {'PASS' if ok else 'FAIL'}  {why}")
