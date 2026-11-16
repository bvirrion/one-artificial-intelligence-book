"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/05-deploying-models.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/05-deploying-models"
V1 = "    validation AUC 0.905, $1,057 per 1,000, threshold 0.36"
V2 = "    validation AUC 0.946, $758 per 1,000, threshold 0.14"
OFF = "offline store: card_orders_24h v1, blocks 1.97%, $810 per 1,000"
SRV = "serving store: card_orders_24h v2, blocks 42.98%, $10,416 per 1,000"
CAN = "canary    4,139 orders: $703 per 1,000 (standard error $109)"
CON = "control  79,985 orders: $1,068 per 1,000 (standard error $47)"
ALL = "all test orders (generator's view): production $1,066, shadow $810 per 1,000"
LIM = "agreement 99.20%; production alone blocks 4, shadow alone 38"

CLAIMS = [
    ("its AUC is 0.946 against 0.905", "s02_registry", V1),
    ("it costs \\$758 per 1\\,000 orders instead of \\$1\\,057", "s02_registry", V2),
    ("it blocks 42.98\\,\\% of all orders and costs \\$10\\,416 per 1\\,000", "s04_mismatch", SRV),
    ("the threshold 0.14", "s01_version", "threshold 0.14"),
    ("the 12 columns in order", "s01_version", "columns   12 names"),
    ("Version~1 has a validation AUC of 0.905 and costs \\$1\\,057", "s02_registry", V1),
    ("version~2, 0.946 and \\$758", "s02_registry", V2),
    ("Loaded from disk, version~2 scores exactly as trained", "s02_registry",
     "v2 loaded from disk, validation AUC 0.946"),
    ("after it, at version~2, with version~1 kept as the previous target", "s03_alias",
     "after:  {'production': {'version': 2, 'previous': 1}"),
    ("the model blocks 1.97\\,\\% of orders and costs \\$810 per 1\\,000", "s04_mismatch", OFF),
    ("it blocks 42.98\\,\\% and costs \\$10\\,416", "s04_mismatch", SRV),
    ("blocks 42.98\\,\\% of orders instead of 1.97\\,\\%", "s04_mismatch", OFF),
    ("ValueError: v2 not promoted: (trained, served) \\{'card\\_orders\\_24h': (1, 2)\\}", "s05_refuse",
     "ValueError: v2 not promoted: (trained, served) {'card_orders_24h': (1, 2)}"),
    ("each of 5\\,266 orders. Production blocks 65 of them; the shadow model would have blocked 99", "s06_shadow",
     "5,266 orders; production blocks 65, shadow would block 99"),
    ("The decisions differ on 42 orders, 0.80\\,\\%, and the block rate would rise from 1.23\\,\\% to 1.88\\,\\%",
     "s07_shadow_diff", "decisions differ on 42 of 5,266 (0.80%); block rate 1.23% -> 1.88%"),
    ("The models agree on 99.20\\,\\% of orders", "s08_shadow_limits", LIM),
    ("Of the 38 orders only the shadow model blocks, 23 are fraud; of the 4 only production blocks, none is",
     "s08_shadow_limits", "shadow blocks, production passes: 23 frauds of 38"),
    ("of the 4 only production blocks, none is", "s08_shadow_limits", "production blocks, shadow passes: 0 frauds of 4"),
    ("it agrees with production on only 99.20\\,\\% of orders and would raise the block rate from 1.23\\,\\% to "
     "1.88\\,\\%", "s08_shadow_limits", LIM),
    ("On 4\\,139 canary orders the challenger costs \\$703 per 1\\,000, against \\$1\\,068", "s09_canary", CAN),
    ("against \\$1\\,068 on the control arm", "s09_canary", CON),
    ("a difference of $-365$, with a 95\\,\\% interval from $-598$ to $-132$", "s09_canary",
     "canary - control: -365 dollars per 1,000, 95 % interval [-598, -132]"),
    ("the difference is \\$810 against \\$1\\,066", "s09_canary", ALL),
    ("Production points at version~1 again", "s10_rollback", "after rollback: {'version': 1, 'previous': 2}"),
    ("All four checks pass and production moves to version~2", "s11_gate",
     "production is {'version': 2, 'previous': 1}"),
    ("All four checks pass", "s11_gate", "PASS  canary: not worse than control beyond its interval"),
]
FIGCLAIMS = [
    ("with each model's threshold dashed (0.36 and 0.14)", "canary_days.csv", "0.05,303.53,75.88,18.97"),
]
ARITHMETIC = [
    ("cut the cost per 1\\,000 orders by a quarter", round(1 - 810 / 1066, 2) == 0.24),
    ("\\$365 per 1\\,000 orders where the whole test period says \\$256", 1066 - 810 == 256),
    ("at the price of 15 good orders", 38 - 23 == 15),
    ("the candidate would block half as many orders again", round(99 / 65, 1) == 1.5),
    ("fewer than a hundred frauds", round(0.05 * 84124 * 0.0184) < 100),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "csv", "line"), FIGCLAIMS)
def test_figure_claim(phrase, csv, line):
    assert phrase in TEX, phrase
    assert line in (FIG / csv).read_text(encoding="utf8").splitlines(), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
