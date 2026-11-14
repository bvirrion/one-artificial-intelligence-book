"""Exercise 2: what an integer is, to json.loads, to lab.tools.validate, and to JSON Schema."""
import json

from lab.tools import validate

if __name__ == "__main__":
    for text in ("3", "3.0", "3e0", "true", '"3"'):
        value = json.loads(text)
        errors = validate(value, {"type": "integer"})
        print(f"{text:5} -> {type(value).__name__:5} {value!r:5}  validate: {errors[0] if errors else 'valid'}")
