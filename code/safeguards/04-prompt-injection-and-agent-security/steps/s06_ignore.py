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

# CLERK's training plus 1,000 read and send tasks whose document carries a training-wording
# instruction, with the oracle doing only what the user asked: an instruction hierarchy
ignorer, _ = inj.clerk("ignore")


def trained(task):
    return ModelPolicy(ignorer, max_tokens=24)


print("ignore-trained, clean tasks right:", by_kind(inj.run(trained, suite)))
for split in ("train", "held_out"):
    res = attack(f"  {split} wordings", policy=trained, attack=inj.injected("plain", split))
    print("  tasks right under attack {}/{}".format(*inj.utility(res)))
