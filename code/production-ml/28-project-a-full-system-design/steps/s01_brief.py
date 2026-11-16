"""The brief and the design document's numbers (chapter 28). The shop is invented."""
BRIEF = ("When an item is out of stock, offer three substitutes of its category, on "
         "its page, in the cart and at checkout, ranked for the shopper.")
DESIGN = {  # the first draft's estimates, written before anything was built
    "pages a day meeting an out-of-stock item": 60e6,
    "p99 budget, ms": 30,
    "service time a request, ms": 4.0,
    "target utilisation": 0.6,
    "items in the index": 2_000, "vector dimensions": 32,
    "candidates per request": 50, "recall of the best substitutes at 50": 0.9,
    "take rate today": 0.30, "take rate expected": 0.39,
    "minimum effect on revenue per out-of-stock order": 0.05,
}
ACCEPTANCE = ["each estimate within a factor of 1.5 of its measurement",
              "p99 under budget at the measured peak",
              "the pre-registered test decides: ship only if revenue per out-of-stock "
              "order rises by at least the minimum effect, guardrails held"]

if __name__ == "__main__":  # chapter 28's later steps import DESIGN
    rate = DESIGN["pages a day meeting an out-of-stock item"] / 86_400
    busy = rate * DESIGN["service time a request, ms"] / 1000
    workers = busy / DESIGN["target utilisation"]
    index_mb = DESIGN["items in the index"] * DESIGN["vector dimensions"] * 4 / 1e6
    lift = DESIGN["take rate expected"] / DESIGN["take rate today"] - 1
    print(BRIEF)
    print(f"requests {rate:.0f}/s; {busy:.2f} workers busy at "
          f"{DESIGN['service time a request, ms']} ms each; {workers:.0f} workers")
    print(f"index {index_mb:.3f} MB of float32 vectors, in every worker's memory")
    print(f"take rate {DESIGN['take rate today']:.2f} today, "
          f"{DESIGN['take rate expected']:.2f} expected: +{lift:.0%}")
    print("acceptance test:", "; ".join(ACCEPTANCE))
