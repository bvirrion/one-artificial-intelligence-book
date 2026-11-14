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
