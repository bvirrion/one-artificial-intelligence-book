"""Exercise 6: a flaky gate rerun until it passes, at temperature 1 with one sample per case."""
from _load import S05
from lab.harness import Decoding

if __name__ == "__main__":
    run, suite, feature, gate = S05["run"], S05["SUITE"], S05["as_model"], S05["gate"]
    hot = suite.replace(decoding=Decoding(temperature=1.0))
    for old, new in (("v1", "v3"), ("v1", "v1"), ("v4", "v5"), ("v1", "v2")):
        tries = []
        for start in range(0, 200, 20):  # ten developers, each rerunning from their own seed
            for t in range(1, 21):
                seed = start + t
                if gate(run(hot, feature(old), seeds=(1000 + seed,)),
                        run(hot, feature(new), seeds=(seed,)))[0] == "accept":
                    break
            else:
                t = None
            tries.append(t)
        passed = [t for t in tries if t]
        shown = " ".join(str(t) if t else "-" for t in tries)
        print(f"{old} -> {new}: passed for {len(passed)} of 10 within 20 runs; runs needed: {shown}")
