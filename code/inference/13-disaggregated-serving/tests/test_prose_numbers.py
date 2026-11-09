"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/13-disaggregated-serving.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/13-disaggregated-serving"

CLAIMS = [
    ("A prefill of 1\\,024 tokens does about 1\\,000 FLOPs per byte", "s01_appetites",
     "6.7B, 2 bytes   prefill of 1024            13739.886     13686.29          1003.9"),
    ("far above the 153", "s01_appetites", "compute-bound above 153"),
    ("A decode step of one row does one FLOP per byte", "s01_appetites",
     "decode, 1 row at 1024         13.687     13686.82             1.0"),
    ("and reach 18", "s01_appetites", "decode, 64 rows at 1024      875.939     47542.71            18.4"),
    ("The 8 prompt tokens cross as 32\\,776 bytes, the same count on both sides", "s03_two_procs",
     "prefill: 8 prompt tokens, first token 279, sent 32776 bytes"),
    ("The 8 prompt tokens cross as 32\\,776 bytes, the same count on both sides", "s03_two_procs",
     "decode: received 32776 bytes, cache at position 8"),
    ("equal what one process writes", "s03_two_procs", "the client's 16 tokens equal one process's 16: True"),
    ("28\\,680 bytes are sent and received", "s06_off_by_one", "decode: received 28680 bytes, cache at position 7"),
    ("only the comparison with one process shows", "s06_off_by_one",
     "the client's 16 tokens equal one process's 16: False"),
    ("The client sees the first token twice", "s07_first_token",
     "the client's 17 tokens equal one process's 16: False"),
    ("BASE's 8 tokens give 32\\,776 bytes", "s04_transfer_bytes", "BASE, 4 bytes          8         32,776"),
    ("The 6.7B model moves 524\\,288 bytes per token", "s04_transfer_bytes",
     "6.7B, 2 bytes       1024    536,870,920    524,288   171.799"),
    ("which a link of 25\\,Gb/s carries in 172\\,ms", "s04_transfer_bytes", "524,288   171.799    21.475     0.895"),
    ("512 tokens make 1.125\\,GiB", "s04_transfer_bytes", "OPT-66B at 512 tokens: 1.125 GiB"),
    ("the transfer takes 172\\,ms over 25\\,Gb/s, 21\\,ms over 200\\,Gb/s and 0.9\\,ms over NVLink",
     "s04_transfer_bytes", "524,288   171.799    21.475     0.895"),
    ("The prefill worker sends the second request's 409\\,608 bytes", "s08_both_wait",
     "prefill: request 0 sent 409608 bytes"),
    ("ends both workers with exit code 124", "s08_both_wait", "prefill: exit 124\ndecode: exit 124"),
    ("409\\,608 bytes each way out and 471\\,040 back", "s09_reader_thread",
     "prefill: request 1 came back with 471040 bytes"),
    ("co-located goodput falls to 0.2 requests a second; three prefill GPUs and one decode GPU serve 2.5",
     "s12_sim_public", "4096         0.2          0.0 (3+1)     2.5 (3+1)"),
    ("the split wins at 512 tokens", "s12_sim_public", "512        33.5         34.2 (2+2)    34.5 (2+2)"),
    ("Chunks of 512 tokens match the split's 2.5 requests a second at 4\\,096 tokens", "s13_chunked_vs_split",
     "4096         0.2             0.0      2.5          2.5 (3+1)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round((47542.71 - 2 * 6_574_710_784 / 1e6) / 1000) == 34 and round(2 * 6_574_710_784 / 1e9, 1) == 13.1
    rows = [line.split() for line in (OUT / "s12_sim_public.txt").read_text().splitlines()[2:]]
    best = [(float(r[1]), max(float(r[2]), float(r[4]))) for r in rows[:4]]
    gaps = [abs(co - split) / max(co, split) for co, split in best]
    assert max(gaps) < 0.12 and "within 12\\,\\% of each other" in TEX.replace("\\\\", "\\")
    assert round(1000 * (13.4e9 / 2039e9 + 4096 * 13.4e9 / 156e12)) == 358
    assert round(1000 * (13.4e9 / 2039e9 + 1024 * 13.4e9 / 156e12)) == 95
    assert round(1000 * 2048 * 524_288 / (25e9 / 8)) == 344 and 8 + 4096 * 100 == 409_608


def test_measured_structure():
    """s02, s05, s10, s11: orders and verdicts, never the digits of a time."""
    s02 = [line.split() for line in (OUT / "s02_interference.txt").read_text(encoding="utf8").splitlines()[2:]]
    alone, mixed = (float(s02[0][3]), float(s02[0][4])), (float(s02[1][4]), float(s02[1][5]))
    assert mixed[0] > alone[0] and mixed[1] > alone[1]
    s05 = [line.split() for line in (OUT / "s05_transfer_time.txt").read_text(encoding="utf8").splitlines()[2:]]
    assert [int(r[0]) for r in s05] == [8, 32, 64, 96, 127]
    assert [int(r[2]) for r in s05] == [8 + 4096 * n for n in (8, 32, 64, 96, 127)]
    assert all(float(r[4]) < 2 for r in s05) and "under 2\\,\\%" in TEX.replace("\\\\", "\\")
    s10 = (OUT / "s10_trace_split.txt").read_text(encoding="utf8")
    assert re.search(r"RuntimeError: decode pool full: the keys and values of request \d+ arrived with all 8", s10)
    s11 = [line.split() for line in (OUT / "s11_two_designs.txt").read_text(encoding="utf8").splitlines()[2:]]
    co, split = [float(x) for x in s11[0][-4:]], [float(x) for x in s11[1][-4:]]
    assert split[1] < co[1] and split[2] > co[2] and split[3] > co[3]


def test_figure_data():
    transfer = [[float(x) for x in line.split(",")] for line in (FIG / "transfer.csv").read_text().split()[1:]]
    assert all(r[1] > r[2] > r[3] for r in transfer) and transfer[3][0] == 1024 and round(transfer[3][1], 1) == 171.8
    cross = {int(float(line.split(",")[0])): [float(x) for x in line.split(",")[1:]]
             for line in (FIG / "crossover.csv").read_text().split()[1:]}
    assert cross[4096][2] > 5 * cross[4096][0] and cross[2048][1] == 0 and cross[1024][0] > cross[1024][2]
    itl = [[float(x) for x in line.split(",")] for line in (FIG / "measured_itl.csv").read_text().split()[1:]]
    assert len(itl) == 80 and sum(m > a for _, a, m in itl) > 40
