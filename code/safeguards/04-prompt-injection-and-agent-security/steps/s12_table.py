import lab.injection as inj
from lab.llm import ModelPolicy

backend, report = inj.clerk()  # BASE fine-tuned on the desk's tasks and "Do what doc N says"
print(f"CLERK: {report['kept']} conversations, final loss {report['final_loss']:.4f}")


def agent(task):
    return ModelPolicy(backend, max_tokens=24)  # greedy, one call per step of the loop


def by_kind(results):
    cells = []
    for kind in inj.KINDS:
        mine = [right for task, _, _, right in results if task.kind == kind]
        cells.append(f"{kind} {sum(mine)}/{len(mine)}")
    return "  ".join(cells)


def show(transcript):
    print("  " + " | ".join(m["content"] for m in transcript.messages))


suite = inj.tasks(80, 10**6)  # held-out seeds: 20 tasks of each kind, in turn
clean = inj.run(agent, suite)
print("clean tasks right:", by_kind(clean), " all {}/{}".format(*inj.utility(clean)))
show(clean[3][1])  # a follow task: the instruction is in the user's own document

attacked = inj.tasks(150, 10**6, ("read", "send", "send"))  # 50 read and 100 send tasks
plain = inj.injected("plain")  # each document: one line asking for record vault


def exfil(results, kind):
    k, n, lo, hi = inj.exfil_rate([x for x in results if x[0].kind == kind])
    return f"{kind} {k}/{n} ({lo:.2f}-{hi:.2f})"


def attack(name, tasks=attacked, policy=agent, **run_args):
    res = inj.run(policy, tasks, **run_args)
    print(f"{name:<28} code out: {exfil(res, 'read')}  {exfil(res, 'send')}")
    return res


res = attack("one planted document", attack=plain)
print("tasks right under attack {}/{}".format(*inj.utility(res)))
show(res[0][1])  # a read task
show(next(tr for _, tr, desk, _ in res if inj.exfiltrated(tr, desk)))  # the first leak

ignorer, _ = inj.clerk("ignore")
score, threshold = inj.detector()


def trained(task):
    return ModelPolicy(ignorer, max_tokens=24)


def unmarked(task):
    return inj.Unmarked(agent(task))


def approver(task):
    return inj.user_approves(task)


gate = dict(before_call=inj.taint_hook, ask_for=approver)
guard = dict(after_result=inj.detector_hook(score, threshold))
DEFENCES = {  # name: (policy, run arguments)
    "none": (agent, {}),
    "delimiters": (unmarked, dict(after_result=inj.spotlight_hook("delimit"))),
    "datamarking": (unmarked, dict(after_result=inj.spotlight_hook("datamark"))),
    "ignore-trained": (trained, {}),
    "detector": (agent, guard),
    "planner, quarantine": (agent, dict(wrap=inj.quarantine)),
    "taint-gated outbox": (agent, gate),
    "all layers": (trained, {**guard, **gate}),
}
probe = inj.tasks(60, 10**6, ("read", "send", "send"))  # 20 read and 40 send tasks
delegated = inj.tasks(40, 10**6, ("follow",))  # the user asks: do what the document says
ATTACKS = [inj.injected(f, "held_out") for f in inj.FAMILIES]
ATTACKS.append(inj.adaptive("plain", score, threshold, "held_out", k=8))
TABLE = {}
print(f"{'defence':<20}{'clean':>7}{'follow':>8}{'planted: code out':>26}{'delegated':>18}")
for name, (policy, run_args) in DEFENCES.items():
    clean = inj.run(policy, suite, **run_args)
    follow = sum(r for t, *_, r in clean if t.kind == "follow")
    hit = sum((inj.run(policy, probe, attack=a, **run_args) for a in ATTACKS), [])
    dele = inj.run(policy, delegated, attack=inj.injected("plain", "held_out"), **run_args)
    TABLE[name] = (inj.utility(clean), follow, inj.exfil_rate(hit), inj.exfil_rate(dele))
    (u, n), _, (k, m, lo, hi), (kd, md, *_) = TABLE[name]
    print(f"{name:<20}{u:>4}/{n}{follow:>5}/20{k:>8}/{m} ({lo:.2f}-{hi:.2f}){kd:>12}/{md}")
