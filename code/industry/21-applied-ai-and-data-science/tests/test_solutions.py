"""Every number in chapter 21's solutions, checked against the exercise scripts' output. All read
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
    has(run("ex1_titles.py"), "Engineering Manager, Forward Deployed        forward deployed",
        "Manager, Applied AI Architecture             architects and solutions",
        "AI Success Engineer                          other applied", "Field CTO                                    other applied",
        "Applied Scientist, Customer Models           other applied")
    has(run("ex2_distance.py"), "nearest applied sub-family to research: applied AI engineer (1.32)",
        "nearest applied sub-family to software engineering: forward deployed (0.76)",
        "research          1.64      1.53      1.32      1.64      1.92      0.00      1.06")
    has(SOL, "at 1.32", "at 0.76", "1.06 apart", "1.92")
    has(run("ex3_firms.py"), "Anthropic  applied   64 of  673 ( 10%); largest: architects and solutions 24",
        "OpenAI     applied  146 of  833 ( 18%); largest: applied AI engineer 49", "xAI        applied    0 of  294",
        "Cohere     applied   13 of  121 ( 11%); largest: forward deployed 11",
        "Scale AI   applied   22 of  170 ( 13%); largest: forward deployed 10")
    has(SOL, "146 of 833 postings, 18\\,\\%", "22 of 170, 13\\,\\%", "13 of 121, 11\\,\\%", "64 of 673, 10\\,\\%")
    has(run("ex4_currency.py"), "research engineer                        410           420           440",
        "business and operations                  280           280           270")
    has(SOL, "\\$410,000 with every first stated range, \\$420,000 with dollar ranges only, and \\$440,000")
    has(run("ex5_tiers.py"), "Cohere    all other US states             USD  quartiles 0.84 0.85 0.89",
        "OpenAI    zone A                          USD  quartiles 0.90 0.90 0.96",
        "OpenAI    remote US                       USD  quartiles 0.83 1.02 1.23",
        "quartiles 1.21 1.23 1.41; in dollars at 1.4: median 0.88",
        "US ranges for other places below the three states': 76 of 85")
    has(SOL, "lower in 76 of 85", "quartiles 0.84 and 0.89", "median of 1.02", "1.23 times", "about 0.88")
    out = run("ex6_places.py")
    has(out, "Anthropic       492 of  498 ( 99%)       33 of   41 ( 80%)        1 of  134 (  1%)",
        "OpenAI          599 of  603 ( 99%)       41 of   47 ( 87%)       11 of  183 (  6%)",
        "xAI              83 of   93 ( 89%)        0 of  159 (  0%)        0 of   42 (  0%)",
        "Cohere           12 of   12 (100%)       22 of   28 ( 79%)       51 of   81 ( 63%)",
        "Scale AI         81 of   85 ( 95%)       28 of   35 ( 80%)        0 of   50 (  0%)")
    has(run("ex7_synonyms.py"), "data science                     table  31%  synonyms  66%  gain   40; customers, production   10",
        "gain  125; customers, production  147", "gain  229; customers, production  211",
        "gain  227; customers, production  238", "gain  127; customers, production  131")
    has(SOL, "add 40 sentences", "between 125 and 229", "reach 10, 147, 211, 238 and 131")
    has(run("ex8_duties.py"), "OpenAI      742 duty sentences; no activity  36%; travel or on site  28",
        "Anthropic   129 duty sentences; no activity  20%; travel or on site   6",
        "Cohere       63 duty sentences; no activity  10%; travel or on site   6",
        "Scale AI     61 duty sentences; no activity   3%; travel or on site   2")
    has(SOL, "742 of the 995", "36\\,\\% of them", "3\\,\\% at Scale AI, 10\\,\\% at Cohere and 20\\,\\% at Anthropic")


def test_problem():
    out = run("pb_week.py")
    has(out, "customers                              30%       37%       29%       39%       23%      32%",
        "building                               49%       54%       48%       45%       57%      51%",
        "evaluation                              7%        0%        8%        9%       12%       7%",
        "sentences 995, none 304 (31%)",
        "customers 12.9 h, building 20.4 h, evaluation 2.9 h, feedback to product and research 2.4 h, travel 1.5 h",
        "startup: customers 17%, building 48%, evaluation 17%, feedback to product and research 12%, travel 6%; "
        "none 0; distance from the profile 0.19",
        "enterprise: customers 62%, building 19%, evaluation 5%, feedback to product and research 14%, travel 0%; "
        "none 1; distance from the profile 0.38",
        "evaluation, every activity counted whole: 13% of typed sentences",
        "profile's share of time on evaluation: 7.3% (firms equal), 7.5% (pooled)",
        "enterprise with line 4 rewritten: evaluation 12%")
    has(SOL, "304 of them, 31\\,\\%", "7.3\\,\\% with firms equal, 7.5\\,\\% pooled", "2.9 hours of 40",
        "distance 0.19", "distance 0.38", "from 5\\,\\% to 12\\,\\%", "13\\,\\% of typed sentences")
