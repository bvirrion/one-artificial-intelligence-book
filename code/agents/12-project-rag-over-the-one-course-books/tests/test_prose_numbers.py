"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Numbers the prose derives are recomputed; the figure data is checked against the
outputs."""
import csv
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/12-project-rag-over-the-one-course-books.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents" / HERE.name

CLAIMS = [
    ("1\\,353 chapters of six series", "s02_index", "biology 2,015, chemistry 1,325"),
    ("The pattern finds 1\\,247 terms. 95 are defined more than once: 83 within one series",
     "s01_questions", "defined more than once: 95, of which 83 within one series and 12"),
    ("1\\,247 terms, 1\\,152 of them defined once", "s01_questions",
     "1,247 terms with a sentence \"A term is a\", 1,152 of them defined once"),
    ("The 325 questions are 60 from each series but mathematics", "s01_questions",
     "325 questions: biology 60, chemistry 60, earth 60, math 25, physics 60, quant 60"),
    ("The index holds 14\\,188", "s02_index", "14,188 chunks of at most 800 characters"),
    ("5\\,995 of them from the quantitative finance series", "s02_index", "quant 5,995"),
    ("One source sentence of 325 does not lie whole", "s02_index",
     "source sentences lying whole in one chunk: 324 of 325"),
    ("The phylogenetic tree's source comes third", "s02_index",
     "3 biology/grade-12/04-phylogenetic-trees#576           <- the source"),
    ("Questions written from their source find it 0.988 of the time, and first 0.982 of the time.",
     "s03_overlap", "written from the sentence  recall at 5 0.988  at 1 0.982  rare words shared 5.9"),
    ("The same sources asked by the term alone come back 0.785 of the time.", "s03_overlap",
     "the term alone             recall at 5 0.785  at 1 0.489  rare words shared 1.2"),
    ("Earth sciences 0.917 and quantitative finance 0.900, biology and physics 0.650",
     "s04_retrieval_eval", "earth        60   0.747 [0.658, 0.837]   0.917 [0.846, 0.987]"),
    ("Earth sciences 0.917 and quantitative finance 0.900, biology and physics 0.650",
     "s04_retrieval_eval", "physics      60   0.428 [0.327, 0.528]   0.650 [0.528, 0.772]"),
    ("A term that 1 to 4 chunks name comes back 0.962 of the time; one that 20 to 99 name, 0.286.",
     "s04_retrieval_eval", "term in   1-4 chunks: 183 questions, recall at 5 0.962"),
    ("A term that 1 to 4 chunks name comes back 0.962 of the time; one that 20 to 99 name, 0.286.",
     "s04_retrieval_eval", "term in 20-99 chunks:  49 questions, recall at 5 0.286"),
    ("The median biology term is named by 11.5 chunks, the median quantitative one by 2",
     "s04_retrieval_eval", "biology 11.5, chemistry 2, earth 3, math 10, physics 7, quant 2"),
    ("the answerer quotes it 169 times of 255, and another sentence 86 times, 84 of them",
     "s05_answer", "source in the top 5  quoted the source sentence            169"),
    ("the answerer quotes it 169 times of 255, and another sentence 86 times, 84 of them",
     "s05_answer", "source in the top 5  quoted a sentence of another chunk     84"),
    ("so its coverage is 1.00, against 0.84 for a definition", "s05_answer",
     "What is a proteoglycan?  coverage 0.84"),
    ("so its coverage is 1.00, against 0.84 for a definition", "s05_answer",
     "What is a checkpoint?  coverage 1.00"),
    ("Half the answers are right: 0.526 reach an F1 of 0.5, and 0.526 cite the source.",
     "s06_answer_eval",
     "all         325   0.608 [0.563, 0.653]   0.526 [0.472, 0.581]   0.526 [0.472, 0.581]"),
    ("0.367 for biology and physics, 0.667 for Earth sciences", "s06_answer_eval",
     "earth        60   0.726 [0.630, 0.822]   0.650 [0.528, 0.772]   0.667 [0.546, 0.787]"),
    ("By chapter, the system cites its source 0.634 of the time; by chunk, 0.526. The 35 answers",
     "s07_cite_chapter", "right chapter, another paragraph: 35"),
    ("the passage cited starts 3\\,667 characters later", "s07_cite_chapter",
     "[biology/bachelor-2/08-mammal-reproduction#3667]"),
    ("The source is not in the top five for 0.215 of the questions, and in the top five but not "
     "quoted for 0.337 of the rest", "s08_failures",
     "in the top 5, another sentence quoted  255 cases  rate 0.337 [0.282, 0.397]"),
    ("answered from neither definition 10 times of 12", "s08_failures",
     "defined in two series, none cited       12 cases  rate 0.833"),
    ("Every invented term is answered", "s08_failures",
     "invented term, answered                200 cases  rate 1.000"),
    ("Below 0.8, the system withholds 0.815 of the invented terms and answers 0.920 of the real "
     "questions, and the answers it gives are right 0.552 of the time against 0.520",
     "s08_failures", "          0.8     0.920                0.552              0.185"),
    ("at 0.9 the system answers only 0.289 of the real questions and they are right 0.191",
     "s08_failures", "          0.9     0.289                0.191              0.035"),
    ("recall at 5 falls from 0.361 to 0.133. The index knows 0.55", "s09_languages",
     "asked in French   recall at 5 0.133  words the index knows 0.55"),
    ("recall at 5 falls from 0.361 to 0.133", "s09_languages",
     "asked in English  recall at 5 0.361  words the index knows 0.99"),
    ("Retrieval meets its target in three series, chemistry, Earth sciences and quantitative "
     "finance", "s10_report", "quant       0.900 [0.823, 0.977]      pass"),
    ("Citations fail outright in biology, mathematics and physics", "s10_report",
     "math        0.680 [0.493, 0.867]   unclear  0.400 [0.204, 0.596]      fail"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived():
    assert 255 - 169 == 86 and 325 - 255 == 70
    assert round(1 - 0.185, 3) == 0.815 and round(1 - 0.920, 3) == 0.080
    assert "a loss of 0.080 of real answers" in TEX and "withholds 0.815" in TEX


def test_counts_of_chunks_naming_terms():
    sys.path.insert(0, str(HERE / "steps"))
    from lab.rag import words
    from project import CHUNKS
    texts = [f" {' '.join(words(c.text))} " for c in CHUNKS]
    named = {t: sum(f" {' '.join(words(t))} " in x for x in texts)
             for t in ("protein", "organism", "lock-up period")}
    assert named == {"protein": 204, "organism": 72, "lock-up period": 1}
    assert "protein is named by 204 and organism by 72, lock-up period by 1" in TEX
    vocabulary = {w for x in texts for w in x.split()}
    q = "Le facteur $a$ est la mantisse, l'entier $n$ l'exposant."
    assert q in (OUT / "s09_languages.txt").read_text(encoding="utf8")
    assert {w for w in words(q) if w in vocabulary} == {"le", "a", "est", "la", "l", "n"}


def test_figure_matches_outputs():
    rows = list(csv.DictReader(open(FIG / "domains.csv", encoding="utf8")))
    report = (OUT / "s10_report.txt").read_text(encoding="utf8")
    for r in rows:
        line = next(x for x in report.splitlines() if x.startswith(r["domain"]))
        assert f"{r['recall']} [" in line and line.count(f"{r['cites']} [") >= 1
        recall_low = float(r["recall"]) - float(r["recall_minus"])
        assert f"[{recall_low:.3f}," in line
