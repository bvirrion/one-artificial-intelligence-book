"""Only the new word is trained; the adapters stay at zero: the textual-inversion end."""
import _path  # noqa: F401
from s08_drift import fine_tune, report

report("new word only", fine_tune(word_only=True))
