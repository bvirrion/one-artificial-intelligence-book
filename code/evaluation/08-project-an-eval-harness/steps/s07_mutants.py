import evalkit as kit
from accept import acceptance
from mutants import MUTANTS

for mutant in MUTANTS:
    undo = mutant()  # plant the bug in lab.harness, in memory only
    try:
        checks = acceptance(kit, only=(4, 5, 6))
    finally:
        undo()
    print(f"mutant {mutant.__name__}:")
    for n, name, ok, detail in checks:
        print(f"  {n}. {name:<37} {'pass' if ok else 'FAIL'}  {detail}")
