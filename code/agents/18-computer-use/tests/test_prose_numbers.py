"""Each number chapter 18's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("found the Send button in it at (58, 54)", "s06_scale_bug",
     "Send seen at (58, 54) in the 100 x 64 shot; on the screen it is (206, 202, 250, 217)"),
    ("at the box from (206, 202) to (250, 217)", "s06_scale_bug", "(206, 202, 250, 217)"),
    ("a 400 by 256 screen", "s01_desktop", "screen: 400 x 256 pixels, 307,200 bytes"),
    ("307\\,200 bytes of pixels", "s01_desktop", "307,200 bytes"),
    ("a pixel of Send is blue", "s01_desktop", "a pixel of Send, at (219, 141): (37, 99, 235)"),
    ("a scroll moves five boxes", "s02_actions", "5 boxes moved"),
    ("a click at Send's old centre then misses", "s02_actions",
     "{'action': 'click', 'x': 241.0, 'y': 141.0}    -> nothing at (241, 141)"),
    ("typing with nothing focused does nothing", "s02_actions", "-> nothing has the focus"),
    ("seven actions, 1.4 seconds, and every message sent", "s03_tree_policy",
     "banner True : 200 of 200 sent right, 1.4 s a run"),
    ("right for 0.929 of the names over 300 screens", "s04_grounding", "all      right 0.929"),
    ("from 0.810 for To to all of OK", "s04_grounding", "To       right 0.810"),
    ("Right 0.929 of the time", "s04_grounding", "OK       right 1.000"),
    ("the smallest row hit nine times in ten is 13 pixels high", "s05_size",
     "nine in ten: from rows of 13 px"),
    ("with rows of 14 and 23 just under", "s05_size",
     "scale 1/2, clicks on target   0.57  0.84  0.94  0.89  0.94  0.98  0.99  0.93  0.86"),
    ("the best being hit 0.85 of the time, and at an eighth 0.35", "s05_size",
     "scale 1/4, clicks on target   0.17  0.42  0.66  0.73  0.77  0.85  0.80  0.81  0.72"),
    ("at an eighth, at most 0.35", "s05_size",
     "scale 1/8, clicks on target   0.00  0.05  0.11  0.23  0.28  0.33  0.35  0.34  0.35"),
    ("every click lands in the top left quarter of the screen, on nothing", "s06_scale_bug",
     "nothing at (77, 33) | nothing has the focus | nothing at (78, 36)"),
    ("and no message is sent", "s06_scale_bug", "0 of 100 sent right"),
    ("At 267 milliseconds the banner began", "s07_stale", "the banner comes at 267 ms"),
    ("Friday was typed after Ana Ruiz", "s07_stale", "To: 'Ana RuizFriday'  Subject: ''"),
    ("the one for Send landed on Message too", "s07_stale",
     "focus To | typed into To | focus To | typed into To | focus Message | typed into Message |"),
    ("lifts the runs with a banner from 46 to 119 of 200", "s07_stale",
     "banner True , one shot an action: 119 of 200 sent right"),
    ("one screenshot a task sends 46 messages of 200", "s07_stale",
     "banner True , one shot a task   : 46 of 200 sent right"),
    ("On calm runs the two ways are close, 182 and 187 of 200", "s07_stale",
     "banner False, one shot a task   : 182 of 200 sent right"),
    ("182 and 187 of 200", "s07_stale", "banner False, one shot an action: 187 of 200 sent right"),
    ("At 187 milliseconds a dialog opened", "s08_modal", "the dialog opens at 187 ms"),
    ("which ended up holding the whole message", "s08_modal",
     "the draft's name: 'Ana RuizFridayThe plans are ready.'  sent right: False"),
    ("both agents send 20 or 21 messages of 200", "s08_modal",
     "pixels: 20 of 200 sent right; text typed into the dialog in 156"),
    ("20 or 21 messages", "s08_modal", "tree  : 21 of 200 sent right"),
    ("the wait rule lifts it from 0.67 to 0.79", "s09_wait",
     "banner True  dialog False wait rule True : 0.79 sent right, 3.06 s, 18.6 shots a run"),
    ("from 0.67 to 0.79", "s09_wait",
     "banner True  dialog False wait rule False: 0.67 sent right, 2.00 s, 8.0 shots a run"),
    ("brings the agent back to 0.89 and 0.91", "s09_wait",
     "banner False dialog True  wait rule False: 0.89 sent right, 2.78 s, 10.9 shots a run"),
    ("a calm run takes 2.0 seconds and 8 screenshots without the rule, 2.8 seconds and 16 with it",
     "s09_wait", "banner False dialog False wait rule True : 0.91 sent right, 2.80 s, 16.0 shots"),
    ("the banner and dialog runs at 0.86", "s09_wait",
     "banner True  dialog True  wait rule True : 0.86 sent right, 4.02 s, 23.9 shots a run"),
    ("40 tokens for the half-size screenshot, 150 at full size, 1\\,334 for a 1280 by 800 screen",
     "s10_cost", "a screen of     1280 x 800   1334 tokens"),
    ("519 tokens for the tree as JSON and 117 as text", "s10_cost",
     "the tree as text:  144 characters,  117 tokens"),
    ("519 tokens", "s10_cost", "the tree as JSON:  607 characters,  519 tokens"),
    ("a 2560 by 1600 one is over the limit", "s10_cost", "a screen of     2560 x 1600  5336 tokens"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived():
    assert round(0.929 ** 4, 2) == 0.74 and "about three times in four" in TEX
    assert 5336 > 4784 and "4\\,784 visual tokens" in TEX
    assert (16 * 1334, 24 * 1334) == (21344, 32016) and "21\\,000 to 32\\,000" in TEX
    size = (ROOT / "figdata/agents" / HERE.name / "size.csv").read_text().splitlines()
    assert "13,0.940,0.655,0.115" in size and "18,0.985,0.850,0.325" in size
    wait = (ROOT / "figdata/agents" / HERE.name / "wait.csv").read_text().splitlines()
    assert "banner,1,0.67,0.79,2.00,3.06" in wait and "calm,0,0.91,0.91,2.00,2.80" in wait
