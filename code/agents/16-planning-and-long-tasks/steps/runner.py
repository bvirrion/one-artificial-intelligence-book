"""Chapter 16's agent, a STAND-IN: it plans from its own notes, the steps it did and the
notices it read, then runs the plan. Its knobs are the options of run(); its mistakes are the
world's chance error, which it never sees unless a check finds them."""
import random
import re

from world import StepFailed


def todo(world, notes):
    """The steps the notes say are left: never done, done before their source changed (a
    change noticed with a step comes after it), or done before a prerequisite that is left or
    was done later."""
    done, changed, left = notes["done"], notes["changed"], set()
    for a in world.steps():
        t, m = done.get(a), a.partition(" ")[2]
        if t is None or changed.get(m, -1) >= t or any(
                p in left or done[p] > t for p in world.needs(a)):
            left.add(a)
    return [a for a in world.steps() if a in left]


def run(world, budget, replan=False, verify=None, retries=None, notes=None, save=None,
        log=None, kill=None, seed=0):
    """Plan once, then run the plan; replan: plan again after each step; verify: (recall,
    cost), a check after each step; retries: tries of one step before giving up; save(notes):
    after each step that completes; log(step): before each step; kill: the step during which
    the process dies, after the log and before the step has any effect."""
    notes = notes or {"done": {}, "changed": {}}
    plan, used, tries, rng = todo(world, notes), 0, 0, random.Random(f"check:{seed}")
    while plan:
        if log:
            log(plan[0])
        if used >= budget or used == kill:
            return {"right": world.released(), "steps": used, "end": "budget" if
                    used >= budget else "killed", "notes": notes}
        used += 1
        try:
            out = world.do(plan[0])
        except StepFailed as e:
            tries += 1
            if retries is not None and tries >= retries:
                return {"right": False, "steps": used, "end": f"blocked: {e}", "notes": notes}
            continue  # try the same step again
        tries = 0
        notes["done"][plan[0]] = world.clock
        for m in re.findall(r"the source of (\w+) changed", out):
            notes["changed"][m] = world.clock
        if verify:
            used += verify[1]
            if not world.record[plan[0]][2] and rng.random() < verify[0]:
                del notes["done"][plan[0]]  # found wrong: do it again
                continue
        if save:
            save(notes)
        plan = todo(world, notes) if replan else plan[1:]
    return {"right": world.released(), "steps": used, "end": "plan done", "notes": notes}
