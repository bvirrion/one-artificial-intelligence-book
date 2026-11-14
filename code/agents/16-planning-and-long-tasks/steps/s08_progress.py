import json
import tempfile
from pathlib import Path

from runner import run, todo
from world import World

progress = Path(tempfile.mkdtemp()) / "progress.json"


def save(notes):  # after each completed step: write a new file, then rename it over the old
    progress.with_suffix(".tmp").write_text(json.dumps(notes))
    progress.with_suffix(".tmp").replace(progress)


world = World(13, seed=0, changes={20: "m02"})
first = run(world, budget=200, replan=True, save=save, kill=21)
print(f"first run: {first['end']} after {first['steps']} steps, "
      f"during '{todo(world, first['notes'])[0]}'")
notes = json.loads(progress.read_text())
print(f"progress.json: {len(notes['done'])} distinct steps done, changed {notes['changed']}")
second = run(world, budget=200, replan=True, notes=notes)
print(f"resumed: {second['end']} after {second['steps']} more steps; "
      f"right: {world.released()}")

again = World(13, seed=0, changes={20: "m02"})
run(again, budget=200, replan=True, kill=21)
scratch = run(again, budget=200, replan=True)  # no notes: everything from the start
print(f"from scratch instead: {scratch['steps']} more steps; right: {again.released()}")
