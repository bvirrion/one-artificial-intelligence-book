"""Weekend problem: grade a record. Five invented public projects, each described by the
artefacts it states, are scored with the chapter's audit: rerunnability (tests pass on a clean
checkout, data available, seeds named, machine named), clarity (a README with the command to run,
captured results, a write-up) and scope (the size of the claim, 1 to 3, a judgement). A reviewer
can verify a project in an hour if its tests pass on a clean checkout, its data is available,
and setup plus its fastest stated run take at most 60 minutes."""
PROJECTS = {
    "A reproduction of a published result": dict(
        readme=1, results=1, writeup=1, tests_pass_clean=1, data="public, 2 GB", seeds=3, machine=1,
        setup=15, run=40, fast_run=None, scope=2),
    "B merged library contribution": dict(
        readme=1, results=0, writeup=0, tests_pass_clean=1, data="none needed", seeds=0, machine=0,
        setup=10, run=5, fast_run=None, scope=1),
    "C fine-tuning notebook and blog post": dict(
        readme=0, results=1, writeup=1, tests_pass_clean=0, data="private", seeds=0, machine=1,
        setup=30, run=360, fast_run=None, scope=2),
    "D benchmark leaderboard entry": dict(
        readme=1, results=1, writeup=0, tests_pass_clean=0, data="public, 40 GB", seeds=1, machine=1,
        setup=20, run=20, fast_run=None, scope=1),
    "E GPT from scratch on a small corpus": dict(
        readme=1, results=1, writeup=1, tests_pass_clean=1, data="in the repository", seeds=2, machine=0,
        setup=5, run=90, fast_run=10, scope=3),
}
HOUR = 60


def available(data):
    return not data.startswith("private")


def rerun(p):
    return p["tests_pass_clean"] + available(p["data"]) + (p["seeds"] > 0) + p["machine"]


def clarity(p):
    return p["readme"] + p["results"] + p["writeup"]


def minutes(p):
    return p["setup"] + min(r for r in (p["run"], p["fast_run"]) if r is not None)


def verifiable(p):
    return bool(p["tests_pass_clean"]) and available(p["data"]) and minutes(p) <= HOUR


print(f"{'project':40}{'rerun /4':>9}{'clarity /3':>11}{'scope':>6}{'minutes':>8}  in an hour")
for name, p in PROJECTS.items():
    print(f"{name:40}{rerun(p):9}{clarity(p):11}{p['scope']:6}{minutes(p):8}  {'yes' if verifiable(p) else 'no'}")
ranked = sorted(PROJECTS, key=lambda n: -(rerun(PROJECTS[n]) + clarity(PROJECTS[n])))
print("by rerunnability plus clarity:", ", ".join(n[0] for n in ranked))
print("without E's fast run, E takes", PROJECTS["E GPT from scratch on a small corpus"]["setup"]
      + PROJECTS["E GPT from scratch on a small corpus"]["run"], "minutes")
print("verifiable in an hour:", ", ".join(n[0] for n, p in PROJECTS.items() if verifiable(p)))
