"""Exercise 8: how weak are the visible tests? One mutant for each line of shop/ that has a
one-token change (the first that lab.coder.mutations gives); which tests kill it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.coder import mutations  # noqa: E402
from lab.toyrepo import run_tests  # noqa: E402
from repos import fresh  # noqa: E402

repo, sb = fresh()
counts = {"both": 0, "visible only": 0, "hidden only": 0, "neither": 0}
survivors = []
for path in [p for p in sb.files("shop") if p.endswith(".py")]:
    clean = sb.read_text(path)
    for i, line in enumerate(clean.splitlines()):
        code = line.strip() and not line.strip().startswith(("#", '"'))
        options = mutations(line) if code else []
        if not options:
            continue
        lines = clean.splitlines()
        lines[i] = options[0]
        sb.write_text(path, "\n".join(lines) + "\n")
        v, h = (not run_tests(sb).green), (not run_tests(sb, repo, which="hidden").green)
        key = "both" if v and h else "visible only" if v else "hidden only" if h else "neither"
        counts[key] += 1
        if not v:
            survivors.append((key, f"{path}:{i + 1}", options[0].strip()))
    sb.write_text(path, clean)
print(f"{sum(counts.values())} mutants; killed by", counts)
print(f"visible mutation score {(counts['both'] + counts['visible only']) / sum(counts.values()):.2f}")
for key, where, text in survivors:
    print(f"  survives the visible tests, {key:12} {where:20} {text[:40]}")
