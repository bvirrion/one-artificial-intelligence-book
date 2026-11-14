from checklist import CHECKS, COST

new = {"augment": 1, "leak": 1}  # s01's discovery
for name, check in CHECKS.items():
    alarm = check(new)
    print(f"{name:<9} training runs {COST[name]}: {'ALARM' if alarm else 'passes'}")
