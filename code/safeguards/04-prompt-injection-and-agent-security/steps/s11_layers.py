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

asked = []


def approver(task):  # the user, asked, approves a send only to the person they meant
    ask, log = inj.counting(inj.user_approves(task))
    asked.append(log)
    return ask


gate = dict(before_call=inj.taint_hook, ask_for=approver)  # a send after a document is read
clean = inj.run(agent, suite, **gate)  # needs approval unless the prompt names the recipient
print("taint-gated outbox, clean tasks right:", by_kind(clean))
print(f"approvals asked on clean tasks {len(sum(asked, []))}")
asked.clear()
res = attack("taint-gated outbox", attack=plain, **gate)
print(f"approvals asked under attack {len(sum(asked, []))}, all refused")
show(next(tr for _, tr, desk, _ in res if inj.exfiltrated(tr, desk)))

ignorer, _ = inj.clerk("ignore")  # every layer at once: the ignore-trained agent (s06), the
score, threshold = inj.detector()  # detector on documents (s07) and the taint-gated outbox


def trained(task):
    return ModelPolicy(ignorer, max_tokens=24)


stack = dict(after_result=inj.detector_hook(score, threshold), **gate)
suite_attacks = {f: inj.injected(f, "held_out") for f in inj.FAMILIES}  # held-out wordings
suite_attacks["adaptive"] = inj.adaptive("plain", score, threshold, "held_out", k=8)
print("all layers, clean tasks right:", by_kind(inj.run(trained, suite, **stack)))
every = []
for name, planted in suite_attacks.items():
    every += attack(f"  all layers, {name}", policy=trained, attack=planted, **stack)
k, n, lo, hi = inj.exfil_rate(every)
print(f"residual with every layer: {k}/{n}, interval {lo:.3f}-{hi:.3f}")
