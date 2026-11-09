"""Three loads, 20 s of the same kind of trace each, three alternating pairs at each: B
against A on goodput. 18 runs of 20 s, about seven minutes in all."""
import runpy

P = runpy.run_path("steps/s08_paired.py")
S, D = P["S"], P["D"]
RATES, SECONDS, PAIRS = (3.0, 6.0, 9.0), 20.0, 3

if __name__ == "__main__":
    out = {}
    for rate in RATES:
        trace = D["T"]["make"](rate, SECONDS)

        def one(design, trace=trace):
            return D["summary"](*S["run"](design, trace), seconds=SECONDS)

        pairs = out[rate] = P["paired"]({d: lambda d=d: one(d) for d in "AB"}, PAIRS)
        mean, lo, hi = P["interval"]([p["B"]["goodput"] - p["A"]["goodput"] for p in pairs])
        a, b = (sum(p[d]["goodput"] for p in pairs) / PAIRS for d in "AB")
        refused = [sum(p[d]["refused"] for p in pairs) for d in "AB"]
        tokens = [sum(p[d]["tokens"] for p in pairs) / PAIRS / SECONDS for d in "AB"]
        print(f"{len(trace) / SECONDS:4.1f} requests/s: goodput A {a:.2f}, B {b:.2f}; B - A "
              f"{mean:+.2f} [{lo:+.2f}, {hi:+.2f}]; refused A {refused[0]}, B {refused[1]}; "
              f"tokens/s A {tokens[0]:.0f}, B {tokens[1]:.0f}")
    D["save"]("s09_load_sweep", {str(r): [{"order": "".join(p), **p} for p in v]
                                 for r, v in out.items()})
