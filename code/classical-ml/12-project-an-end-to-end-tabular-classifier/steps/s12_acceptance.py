import numpy as np
from s01_table import campaign
from s03_contract import check_contract
from s04_pipeline import auc, pipeline
from s06_sentinel import with_flag
from s09_models import FINAL, split


def accept(columns, table):
    """The project's acceptance test. Return the list of failures: empty means the pipeline may ship."""
    failures = []
    try:
        check_contract(set(columns) - {"contacted", "recent"} | ({"pdays"} if "contacted" in columns else set()))
    except ValueError as e:
        failures.append(str(e))
    fit, choose, _ = split(table)
    model = pipeline(columns).fit(fit[columns], fit["y"])
    score = auc(model, choose, columns)
    shuffled = table.assign(y=np.random.default_rng(0).permutation(table["y"].to_numpy()))  # every row's label
    s_fit, s_choose, _ = split(shuffled)
    chance = auc(pipeline(columns).fit(s_fit[columns], s_fit["y"]), s_choose, columns)
    if abs(chance - 0.5) > 0.05:
        failures.append(f"permuted labels score {chance:.3f}")
    if score > 0.9:
        failures.append(f"suspiciously high: {score:.3f}")
    return failures, score, chance


if __name__ == "__main__":
    table = with_flag(campaign())
    for name, columns in (("final", FINAL), ("mutant keeping duration", FINAL + ["duration"])):
        failures, score, chance = accept(columns, table)
        print(f"{name}: AUC {score:.3f}, permuted {chance:.3f}, {'PASS' if not failures else 'FAIL'}")
        for failure in failures:
            print("  ", failure)
