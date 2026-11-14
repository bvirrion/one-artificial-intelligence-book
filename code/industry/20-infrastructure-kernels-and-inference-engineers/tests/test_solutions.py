"""Every number in chapter 20's solutions, checked against the exercise scripts' output. All read
the derived or typed tables or fixed inputs, so all are exact everywhere."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES,
                          check=True, timeout=600).stdout


def has(out, *strings):
    for s in strings:
        assert s in out, s


def test_exercises():
    has(run("ex1_lines.py"), "Join a high-performance team that ships every week       table -      synonyms performance->B7",
        "Own the on-call rotation for the inference fleet         table 10     synonyms reliability->B8",
        "synonyms linux->B7; cluster scheduling->B8")
    has(run("ex2_overreach.py"), "data centres and hardware: 391 sentences", "data centres           Book 7     47 (12%)",
        "performance            Book 7     19 (5%)", "reliability            Book 8     17 (4%)",
        "observability          Book 8     14 (4%)", "systems languages      Book 10    12 (3%)",
        "interconnects          Book 7     10 (3%)")
    has(SOL, "Of 391 sentences", "rescues 47, 12\\,\\%", "observability 14", "interconnects 10")
    has(run("ex3_gain.py"), "kernels, compilers and performance   B7 +33%, B8 +20%, B10 +8%; most: Book 7",
        "inference and serving                B7 +35%, B8 +48%, B10 +19%; most: Book 8",
        "infrastructure and platforms         B7 +12%, B8 +26%, B10 +10%; most: Book 8")
    has(SOL, "Book~7, 33 points, then Book~8, 20", "Book~8, 48 points, then Book~7, 35", "Book~8, 26 points")
    has(run("ex4_languages.py"), "Rust/C++ 0.5", "Rust/C++ 1.4", "Rust/C++ 1.8", "data ctr  top Python   27%; Rust  13%, C++  13%, Rust/C++ 1.0",
        "security  top Python   28%; Rust  28%, C++  22%, Rust/C++ 1.3", "network   top Python   54%; Rust   0%, C++  15%, Rust/C++ 0.0")
    has(SOL, "kernels 0.5, inference 1.4, infrastructure 1.8, data centres 1.0, security 1.3, networking 0")
    has(run("ex5_firms.py"), "data centres and hardware  26 (41%); kernels, inference and platforms  27 (42%)",
        "data centres and hardware  18 (25%); kernels, inference and platforms  41 (56%)",
        "data centres and hardware  18 (46%); kernels, inference and platforms  11 (28%)",
        "kernels, inference and platforms   6 (100%)", "kernels, inference and platforms   7 (70%)")
    has(SOL, "26 for the physical build-out, 41\\,\\%, and 27 core, 42\\,\\%", "18 build-out, 25\\,\\%, and 41 core, 56\\,\\%",
        "18 build-out, 46\\,\\%, and 11 core, 28\\,\\%", "10, 7 core, 70\\,\\%")
    has(run("ex6_wages.py"), "difference -0.3%", "difference +3.2%", "difference +7.4%",
        "developers $132,210, research scientists $148,430")
    has(SOL, "$-0.3$\\,\\%", "3.2\\,\\% more", "7.4\\,\\% more", "\\$132,210", "\\$148,430")
    has(run("ex7_chapters.py"), "24 Performance modelling   47", "ch. 1 Why parallel training is hard                          25",
        "ch. 19 Observability                                         25", "ch. 16 Kubernetes for training                               24",
        "18 Failure mod   23", "ch. 11 Storage                                               20",
        "ch. 23 Linux for accelerators                                15", "Project: a small serving engine (C++ and Rust)        14",
        "20 of 25 synonym rows used; unused: batching, compilers, interconnects, kv cache, number formats")
    has(SOL, "take 47 sentences", "25 each", "Kubernetes, 24", "reliability, 23", "storage, 20", "Linux, 15",
        "systems languages, 14", "batching, compilers, interconnects, the KV cache and number formats")
    out = run("ex8_performance.py")
    for row in ("kernels, compilers and performance      47%    81%       69%", "inference and serving                   65%    84%       81%",
                "infrastructure and platforms            23%    52%       50%", "data centres and hardware               14%    45%       42%",
                "networking                              13%    45%       44%", "security                                50%    66%       66%"):
        assert row in out, row
    has(SOL, "69\\,\\% of their 81\\,\\%", "81\\,\\% of 84\\,\\%", "50\\,\\% of 52\\,\\%", "42\\,\\% of 45\\,\\%",
        "44\\,\\% of 45\\,\\%", "all of 66\\,\\%", "lose 12 points")


def test_problem():
    out = run("pb_hours.py")
    has(out, "  5. met ", "  8. met ", "  7. project: Book 7 ch. 14",
        "  8. project: Book 10 ch. 16", "  4. met                                observability, reliability",
        "  6. met                                python", "  8. met                                reliability",
        "  1. one book: B7 ch. 3                 accelerators, distributed systems",
        "  3. one book: B7 ch. 3, B7 ch. 5", "  6. one book: B7 ch. 9, B7 ch. 16", "  2. one book: B10 ch. 2, B10 ch. 9",
        "  5. one book: B10 ch. 1                inference, kubernetes",
        "chapters needed 7, 114 pages, 46 hours", "chapters needed 6, 102 pages, 41 hours",
        "chapters needed 5, 79 pages, 32 hours", "hours to cover each family: kernels 46, inference 41, infrastructure 32")
    has(SOL, "7 chapters, 114 pages, 46 hours", "6 chapters, 102 pages, 41 hours", "5 chapters, 79 pages, 32 hours",
        "29, 26 and 20", "68, 61 and 47")
    assert [int(p * 0.25 + 0.5) for p in (114, 102, 79)] == [29, 26, 20]
    assert [int(p * 0.6 + 0.5) for p in (114, 102, 79)] == [68, 61, 47]
