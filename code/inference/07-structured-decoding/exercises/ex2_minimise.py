"""Exercise 7.2: the subset construction does not give the smallest automaton. Merge the states no text can tell
apart (Moore's refinement) and count what is left, for the integer of s03 and for the chapter's schema."""
import numpy as np
from lab.grammar import json_schema_to_regex, regex_to_dfa

SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}


def minimal_states(dfa):
    """Start from accepting / not accepting; split a group while two of its states go, on some byte, to different
    groups (-1, nowhere, is a group of its own). The groups that are left are the minimal automaton's states."""
    group = dfa.accept.astype(np.int64)
    while True:
        rows = np.where(dfa.trans >= 0, group[np.maximum(dfa.trans, 0)], -1)
        keys = {}
        refined = np.array([keys.setdefault((group[s], rows[s].tobytes()), len(keys)) for s in range(len(group))])
        if len(keys) == len(set(group.tolist())):
            return len(keys)
        group = refined


for name, pattern in (("integer of s03", "-?(0|[1-9][0-9]*)"), ("schema of s08", json_schema_to_regex(SCHEMA)),
                      ("name of up to 48", json_schema_to_regex({"type": "string", "maxLength": 48}))):
    dfa = regex_to_dfa(pattern)
    print(f"{name:17} {len(dfa.trans):4} states after the subset construction, {minimal_states(dfa):4} minimal")
