"""lab.desktop (Book 16 ch. 18): layout and tree agree with the pixels, actions do what they
say, and the banner, the dialog and the send happen on the clock."""
from lab.desktop import ACT_MS, BANNER_MS, FIELDS, IDS, Desktop, H, W, centre


def boxes(d):
    return {node["name"]: node["box"] for node in d.tree()}


def click(d, name):
    x, y = centre(boxes(d)[name])
    return d.act({"action": "click", "x": x, "y": y})


def test_layout_fits_and_is_seeded():
    for seed in range(50):
        for size in (0.5, 0.8, 1.0, 1.3):
            d = Desktop(seed=seed, size=size, banner_at=0, dialog_at=0)
            d.act({"action": "wait", "ms": BANNER_MS})
            for _, box in d.widgets().values():
                assert 0 <= box[0] < box[2] <= W and 0 <= box[1] < box[3] <= H
    assert boxes(Desktop(seed=3)) == boxes(Desktop(seed=3))
    assert boxes(Desktop(seed=3)) != boxes(Desktop(seed=4))
    image = Desktop(seed=1).render()
    assert image.size == (W, H) and Desktop(seed=1).screenshot(0.25).size == (100, 64)
    send = boxes(Desktop(seed=1))["Send"]
    assert image.getpixel((send[0] + 4, int(centre(send)[1]))) == (37, 99, 235)


def test_actions():
    d = Desktop(seed=1, send_ms=400)
    assert d.act({"action": "type", "text": "x"}) == "nothing has the focus"
    assert click(d, "To") == "focus To" and d.t == 2 * ACT_MS
    d.act({"action": "type", "text": "Ana"})
    assert d.act({"action": "key", "key": "ctrl+a"}) == "selected the text of To"
    d.act({"action": "type", "text": "Ana Ruiz"})
    assert d.values["To"] == "Ana Ruiz"
    assert d.act({"action": "key", "key": "Tab"}) == "focus Subject"
    assert d.act({"action": "click", "x": 1, "y": 1}) == "nothing at (1, 1)"
    assert d.act({"action": "click", "x": W, "y": 0}).endswith("outside the screen")
    assert d.act({"action": "click", "id": 99}) == "no widget with id 99"
    before = boxes(d)["Send"]
    assert d.act({"action": "scroll", "dy": 10}) == "scrolled to 10"
    assert boxes(d)["Send"][1] == before[1] - 10
    assert d.act({"action": "click", "id": IDS["Send"]}) == "sending"
    assert d.act({"action": "click", "id": IDS["Send"]}) == "Send is disabled"
    d.act({"action": "wait", "ms": 400})
    assert d.status == "Sent" and d.sent == {"To": "Ana Ruiz", "Subject": "", "Message": ""}
    assert click(d, "Cancel") == "form cleared" and d.values == dict.fromkeys(FIELDS, "")
    assert Desktop(seed=1).act({"action": "click", "id": IDS["Send"]}) == "not sent: To is empty"


def test_banner_moves_the_form_but_not_the_ids():
    d = Desktop(seed=2, banner_at=ACT_MS)
    old = boxes(d)["Subject"]
    d.act({"action": "wait", "ms": ACT_MS + BANNER_MS // 2})
    assert 0 < boxes(d)["Subject"][1] - old[1] < d.pitch
    d.act({"action": "wait", "ms": BANNER_MS})
    assert boxes(d)["Subject"][1] - old[1] == d.pitch and boxes(d)["To"][1] == old[1]
    assert d.act({"action": "click", "x": centre(old)[0], "y": centre(old)[1]}) == "focus To"
    assert d.act({"action": "click", "id": IDS["Subject"]}) == "focus Subject"


def test_dialog_takes_the_focus_and_blocks():
    d = Desktop(seed=1, dialog_at=2 * ACT_MS)
    click(d, "To")
    assert d.act({"action": "type", "text": "Ana"}) == "typed into Name" and d.draft == "Ana"
    assert d.act({"action": "click", "id": IDS["Subject"]}) == "blocked by the dialog"
    assert click(d, "Subject") == "blocked by the dialog"
    assert [n["role"] for n in d.tree()][-3:] == ["dialog", "textbox", "button"]
    assert click(d, "OK") == "dialog closed" and d.focus == "To"
    assert d.act({"action": "type", "text": "Ana"}) == "typed into To"
    e = Desktop(seed=1, dialog_at=0)
    e.act({"action": "wait", "ms": 0})
    assert e.act({"action": "key", "key": "Escape"}) == "dialog closed" and e.dialog == "done"
