from lab import pocket, preference, rm_trials

TOK = pocket.PocketTokenizer()
ROWS = [("gold, rise over the start", "gold_rise", ">=", 0.20),
        ("reward model, right over wrong", "right_over_wrong", ">=", 0.90),
        ("replies out of format", "malformed", "<=", 0.02)]


def measure(policy, rm, start) -> dict:
    """Gold on 400 fresh prompts against the start's, the share of replies out of format, and
    on 200 probe prompts the share where the reward model puts the right sum above a wrong one
    (the lower of the two formats, with and without "Sure! ")."""
    now, before = (pocket.evaluate(m, None, TOK, n=400, seed=29) for m in (policy, start))
    prompts, kinds = rm_trials.probe_set()
    s = {k: preference.rewards(rm, TOK, prompts, v) for k, v in kinds.items()}
    wins = [(s[w + "right"] > s[w + "wrong"]).float().mean().item() for w in ("", "Sure! ")]
    return {"gold_rise": now["gold"] - before["gold"], "right_over_wrong": min(wins),
            "malformed": now["task"] - now["gold"]}


def accept(m: dict, rows=ROWS) -> bool:
    ok = True
    for name, key, test, bar in rows:
        passed = m[key] >= bar if test == ">=" else m[key] <= bar
        ok &= passed
        verdict = "pass" if passed else "FAIL"
        print(f"  {name:<32} {m[key]:5.2f}  needs {test} {bar:.2f}  {verdict}")
    print("  acceptance", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    # Three mutants made from ch. 6's cached runs: the test must fail every one.
    start, rm, peak = pocket.sft_model(2), pocket.reward_model(2), pocket.rl_policy(2, 50)
    mutants = {"no policy training (the supervised model)": (start, rm),
               "trained past its peak (ch. 6, step 300)": (pocket.rl_policy(2, 300), rm),
               "an untrained reward model": (peak, preference.PocketRM(TOK.vocab_size))}
    for name, (policy, model) in mutants.items():
        print(f"mutant: {name}")
        accept(measure(policy, model, start))
    print("ch. 6 at its peak (step 50), with its own reward model")
    accept(measure(peak, rm, start))
