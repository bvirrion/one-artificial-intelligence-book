"""The acceptance test applied to a change that changes nothing: a second, identical setup. It
must come out not faster and bit-identical, or the test itself is broken."""
from acceptance import FLOOR, accept
from project import Setup

print(f"noise floor from s02: {FLOOR:.3f}; a change's interval must lie below {1 - FLOOR:.3f}")
accept("no change", Setup)
