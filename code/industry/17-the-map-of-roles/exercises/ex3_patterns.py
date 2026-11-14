"""Exercise 3: five patterns tried on eight invented lines. Which match, and which should?"""
import re

LINES = ["Experience with C++ and Rust", "Strong C++17 skills", "Built ML-based ranking at scale",
         "Familiar with LLMs and RLHF", "Worked on R&D for HTML tooling",
         "Hands-on with PyTorch/JAX", "You will evaluate models", "Shipped evals for agents"]
PATTERNS = {"c++ bounded": r"\bc\+\+\b", "c++ plain": r"c\+\+", "ml word": r"\bml\b",
            "llm word": r"\bllms?\b", "evals word": r"\bevals?\b"}
print(f"{'line':36}" + "".join(f"{k:>12}" for k in PATTERNS))
for line in LINES:
    low = line.lower()
    print(f"{line:36}" + "".join(f"{'yes' if re.search(rx, low) else '-':>12}"
                                 for rx in PATTERNS.values()))
