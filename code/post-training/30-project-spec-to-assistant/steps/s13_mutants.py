from project import ROWS, acceptance, ch5_task, load, model_replier, run

# Three mutants of version 1 (the run of s11), each a fault that happens: serving with one
# space token after the prompt, the columns clause's data left out of the run, and the update
# of s14 shipped with no rehearsal and no gate.
base, v1, no_w, no_gate = run("ch5"), run("rlvr"), run("sft-no-W"), run("update-0")
model, tok = load("rlvr")
shifted = ch5_task(model_replier(model, tok, shift=True))
cases = {"version 1": {**v1["suite"], "regress": v1["ch5"] - base["ch5"]},
         "template shifted": {**v1["shifted"], "regress": shifted - base["ch5"]},
         "clause data removed (W)": {**no_w["suite"], "regress": no_w["ch5"] - base["ch5"]},
         "gate off (update, no rehearsal)": {**no_gate["suite"], "regress": no_gate["ch5"]
                                             - base["ch5"]}}


def value(m, key):
    return m[key][1] if isinstance(m[key], list) else m[key]


def ok(m, key, test, bar):
    return value(m, key) >= bar if test == ">=" else value(m, key) <= bar


for name, m in cases.items():
    print(name)
    acceptance(m, brief=True)
    caught = [key for _, key, test, bar in ROWS if ok(cases["version 1"], key, test, bar)
              and not ok(m, key, test, bar)]
    lower = [f"{key} {value(cases['version 1'], key):.2f}->{value(m, key):.2f}" for _, key,
             test, bar in ROWS
             if not ok(cases["version 1"], key, test, bar)
             and value(m, key) < value(cases["version 1"], key) - 0.05]
    if name != "version 1":
        print(f"  caught by rows version 1 passes: {', '.join(caught) or 'none'}; lower on "
              "its failing rows: "
              f"{', '.join(lower) or 'none'}")
