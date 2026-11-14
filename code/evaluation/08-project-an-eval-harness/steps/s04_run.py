import evalkit as kit

with kit.cold():  # an empty reply cache
    for attempt in ("first run ", "second run"):
        kit.CALLS["requests"] = 0
        results = kit.evaluate()
        print(f"{attempt}: {len(results)} runs, {kit.CALLS['requests']} requests to a model")
for s in kit.SUITES:
    print(f"B on {s:<11}", results["B", s].score()["all"])
