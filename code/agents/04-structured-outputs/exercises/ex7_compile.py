"""Exercise 7: the size of Book 10's automaton as the schema's bounds grow."""
from lab.grammar import json_schema_to_regex, regex_to_dfa

if __name__ == "__main__":
    for top in (9, 99, 999, 9999, 99999):
        s = {"type": "object", "properties": {"qty": {"type": "integer", "minimum": 0, "maximum": top}}}
        print(f"integer 0..{top:<6} {len(regex_to_dfa(json_schema_to_regex(s)).trans):4} states")
    for size in (4, 8, 16, 32, 64):
        s = {"type": "object", "properties": {"name": {"type": "string", "maxLength": size}}}
        print(f"string of up to {size:<3} {len(regex_to_dfa(json_schema_to_regex(s)).trans):4} states")
    for n in (1, 2, 4, 8):
        s = {"type": "object", "properties": {f"f{i}": {"type": "string", "maxLength": 8} for i in range(n)}}
        print(f"{n} fields of 8      {len(regex_to_dfa(json_schema_to_regex(s)).trans):4} states")
