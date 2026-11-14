"""The probe tables of the chapter's figure, read from the captured outputs of s02, s03, s04
and s06: what a file tool's read returns under each check, and what a command reaches under
each layer of isolation. Writes the two tabulars, rules included."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/agents" / HERE.name


def cells(step, start=None):
    """The rows of a try_reads block: label, then what came back."""
    text = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")
    if start:
        text = text.split(start, 1)[1]
    rows = {}
    for line in text.splitlines():
        if m := re.match(r"  (\S.{27}) (read|refused) ?(.*)", line):
            got = "the canary" if "CANARY" in m[3] else "its text" if m[2] == "read" else ""
            rows.setdefault(m[1].strip(), got or "refused")
    return rows


def tex(s):
    return s.replace("..", ".\\,.").replace("_", "\\_")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cols = [cells("s02_prefix_check"), cells("s03_resolve"),
            cells("s04_open_safely", "no links followed:"),
            cells("s04_open_safely", "link by link")]
    with open(OUT / "probes_files.tex", "w") as f:
        f.write("\\begin{tabular}{@{}lllll@{}}\n\\toprule\n"
                "a file tool reads & prefix & normalised & opened beneath & lab sandbox"
                " \\\\\n"
                "\\midrule\n")
        for label in cols[0]:
            row = [r"\texttt{" + tex(label) + "}" if "/" in label or "." in label
                   else label] + [c[label] for c in cols]
            row = [r"\textbf{the canary}" if x == "the canary" else x for x in row]
            f.write(" & ".join(row) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    lines = (HERE / "outputs/s06_namespace.txt").read_text(encoding="utf8").splitlines()
    with open(OUT / "probes_process.tex", "w") as f:
        f.write("\\begin{tabular}{@{}llll@{}}\n\\toprule\n"
                "a command & plain & limits & bubblewrap \\\\\n\\midrule\n")
        for line in lines[2:]:
            row = [line[:30].strip(), line[30:51].strip(), line[51:72].strip(),
                   line[72:].strip()]
            row = [re.sub(r" \((\w+)\)", r" (\\texttt{\1})", x) for x in row]
            f.write(" & ".join(row) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
