"""The decision, the two designs, the metric and the rule, written before any run."""
QUESTION = "two engines, one front end: requests round robin, or each session to one engine?"
DESIGNS = {"A": "round robin: request i to engine i mod 2, whatever it holds",
           "B": "by session: each turn to engine session mod 2, which holds its prefix"}
TTFT, ITL = 0.5, 0.020  # chapter 9's targets: first token within 0.5 s, mean gap 20 ms
PAIRS, LEVEL = 6, 0.95  # alternating pairs of runs, and the interval's level


def good(rec):
    """A request that met both targets; a refused or unfinished one never does."""
    if getattr(rec, "refused", None) or not rec.times:  # simulated records have no refusals
        return False
    gap = (rec.done - rec.first) / (len(rec.times) - 1) if len(rec.times) > 1 else 0.0
    return rec.first - rec.arrival <= TTFT and gap <= ITL


def goodput(records, seconds):
    """Requests a second that met both targets, over the trace's window."""
    return sum(map(good, records)) / seconds


RULE = [f"B if its goodput beats A's by more than A differs from A, and a {LEVEL:.0%}",
        f"interval over {PAIRS} paired runs excludes zero; and if its compute for the",
        "same trace is not higher. Otherwise A, the simpler."]
CHANGE = ["a load where the sign changes", "a tail over the target",
          "a fleet where the conclusion reverses"]

if __name__ == "__main__":
    print(f"question: {QUESTION}")
    for name, text in DESIGNS.items():
        print(f"design {name}: {text}")
    print(f"metric: goodput, requests a second with TTFT <= {TTFT} s and mean ITL <= "
          f"{1000 * ITL:.0f} ms")
    print("decide: " + "\n        ".join(RULE))
    print("would change it: " + ";\n                 ".join(CHANGE))
