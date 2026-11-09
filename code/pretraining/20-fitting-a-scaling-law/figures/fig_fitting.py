"""Chart data: the runs of the pool in (P, D), the run chosen next and the target (s01, s09); and the floor form's
E against b over 1,000 resamples of the runs (s04, s06), with the profile of E; and each run's residual in the
fit against its error when left out (s07).

The design comes from the captured outputs. The resamples are refitted here from the cached runs, which trains
nothing; it takes about ten seconds. Writes through lab.runlog.write_csv.
"""
from pathlib import Path

from lab.runlog import write_csv
from lab.scaling import bootstrap_law, pool

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]


def number(text):
    return float(text.replace(",", ""))


if __name__ == "__main__":
    rows = [r.split() for r in lines("s01_design")[1:] if r.split() and r.split()[1][0].isdigit()]
    write_csv(OUT / "design.csv", parameters=[number(r[1]) for r in rows], tokens=[number(r[2]) for r in rows])
    write_csv(OUT / "target.csv", parameters=[934_656, 934_656], tokens=[2**22, 2**21])
    samples = bootstrap_law(pool(), n=1000, seed=0)
    write_csv(OUT / "bootstrap.csv", E=samples.param("E"), b=samples.param("b"), a=samples.param("a"))
    head, *body = lines("s06_identify")[:10]
    prof = [r.split() for r in body]
    write_csv(OUT / "profile.csv", E=[float(r[0]) for r in prof], rmse=[float(r[1]) for r in prof],
              b=[float(r[3]) for r in prof], target=[float(r[4]) for r in prof])
    loo = [r.split() for r in lines("s07_loo")[1:-1]]
    write_csv(OUT / "loo.csv", inside=[float(r[3]) for r in loo], left_out=[float(r[4]) for r in loo],
              ratio=[number(r[1]) / size for r, size in zip(loo, [int(x[1].replace(",", "")) for x in rows],
                                                             strict=True)])
