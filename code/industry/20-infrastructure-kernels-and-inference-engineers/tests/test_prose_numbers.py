"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Every step reads a derived or typed table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("64 for infrastructure and platforms, 16 for kernels, compilers and performance, 12 for inference",
     "s01_systems", "inference and serving                        7         1         2         2         0    12"),
    ("Nearly as many, 62, are the physical build-out", "s01_systems",
     "data centres and hardware                   26        18        18         0         0    62"),
    ("At xAI they are 18 of 39 systems postings, at Anthropic 26 of 64", "s01_systems",
     "all                                         64        73        39         6        10   192"),
    ("Anthropic 64, OpenAI 73, xAI 39, Cohere 6, Scale AI 10; 192 in all", "s01_systems", "   192"),
    ("security 18, kernels, compilers and performance 16, networking 13, inference and serving 12, IT 7",
     "s01_systems", "IT                                           4         1         1         0         1     7"),
    ("Book~7 covers a third of the kernel and performance sentences", "s02_keywords",
     "kernels, compilers and performance          83      47%    33%     2%     7%"),
    ("Book~8 none of the infrastructure sentences", "s02_keywords",
     "infrastructure and platforms               437      23%    11%     0%     3%"),
    ("Book~7 covers 65\\,\\% of the kernel and performance sentences", "s03_synonyms",
     "kernels, compilers and performance    47% > 81%  33% > 65%"),
    ("goes from 47\\,\\% to 81\\,\\%", "s03_synonyms", "47% > 81%"),
    ("Infrastructure goes from 23\\,\\% to 52\\,\\%, Book~8 from none of its sentences to 26\\,\\%",
     "s03_synonyms", "infrastructure and platforms          23% > 52%  11% > 23%   0% > 26%"),
    ("reach 84\\,\\%", "s03_synonyms", "inference and serving                 65% > 84%"),
    ("``performance'' alone reaches 47 sentences", "s03_synonyms", "performance              Book 7     47"),
    ("from 14\\,\\% to 45\\,\\%", "s03_synonyms", "data centres and hardware             14% > 45%"),
    ("CUDA in 19\\,\\%, C++ in 25\\,\\%, Python in 31\\,\\%, Triton in none", "s04_languages",
     "CUDA                 19%        8%        5%"),
    ("Python, Rust and Kubernetes in 58\\,\\% each, C++ in 42\\,\\%, a cloud in 75\\,\\%, Triton in 25\\,\\%",
     "s04_languages", "Kubernetes            0%       58%       44%"),
    ("a cloud in 61\\,\\%, Python in 48\\,\\%, Kubernetes in 44\\,\\%, Rust in 36\\,\\%, Go in 22\\,\\%, "
     "Terraform in 17\\,\\%", "s04_languages", "Terraform             0%        0%       17%"),
    ("research scientists 3.2\\,\\% more", "s05_occupation", "research scientists' median over developers': +3.2%"),
    ("Developers are 44 times as many", "s05_occupation", "jobs ratio 44 to 1"),
    ("a median 21\\,\\% above all developers'", "s05_occupation", "$164,550 (+21% on the median)"),
    ("services 56\\,\\% above theirs", "s05_occupation", "$218,560 (+56% on the median)"),
    ("median annual wage \\$135,980", "s05_occupation", "median $135,980"),
    ("highest 10\\,\\% above \\$230,630", "s05_occupation", "90th $230,630"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    s4 = (OUT / "s04_languages.txt").read_text(encoding="utf8")
    for row in ("Python               31%       58%       48%", "C++                  25%       42%       20%",
                "Rust                 12%       58%       36%", "Go                    6%       17%       22%",
                "cloud                 6%       75%       61%", "Triton                0%       25%        3%"):
        assert row in s4, row
    assert round(36 / 20, 1) == 1.8 and round(58 / 42, 1) == 1.4 and "1.8 and 1.4 times as often" in TEX
    assert 64 + 16 + 12 == 92 and "The three core sub-families are 92 of the 192 postings" in TEX
    assert round(230.63 / 214.67 - 1, 3) == 0.074 and "7.4\\,\\% at the 90th percentile" in TEX
    assert "kernel coverage falls from 81\\,\\% to 69\\,\\%" in TEX
    s1 = (OUT / "s01_systems.txt").read_text(encoding="utf8")
    assert re.search(r"kernels, compilers and performance\s+5\s+9\s+2\s", s1)
    for name in ("tools", "wages"):
        assert (ROOT / "figdata/industry" / HERE.name / f"{name}.csv").exists()
