"""A small desktop to act on (Book 16 ch. 18): a message form, drawn as pixels and as a tree.

    d = Desktop(seed=1)
    d.render()                       # the screen, a 400 x 256 PIL image
    d.screenshot(0.5)                # the same, scaled to half
    d.tree()                         # [{"id": 1, "role": "window", ...}, ...]
    d.act({"action": "click", "x": 260, "y": 45})      # -> "focus To"
    d.act({"action": "type", "text": "Ana"})           # -> "typed into To"

The form has three text boxes (To, Subject, Message) and two buttons (Send, Cancel); its
place, its widths and the order of the buttons come from the seed, and size scales every
widget and font. Time passes only by actions: each lands ACT_MS after it is asked for, and
a wait lasts what it asks. Three things happen on the clock when asked for: a banner that
slides in over BANNER_MS and pushes the form down by one row (banner_at), a modal dialog
that takes the focus (dialog_at), and a send that takes send_ms. Coordinates are pixels of
the full screen, from its top left corner.
"""
import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw, ImageFont

W, H = 400, 256
ACT_MS, BANNER_MS = 200, 400
FIELDS = ("To", "Subject", "Message")
TARGETS = ("To", "Subject", "Message", "Send", "Cancel", "OK")
NAMES = ("window", "banner", *FIELDS, "Send", "Cancel", "status", "dialog", "Name", "OK")
IDS = {name: i + 1 for i, name in enumerate(NAMES)}
INK, BLUE, GREY, PAPER = (31, 41, 55), (37, 99, 235), (209, 213, 219), (255, 255, 255)


def centre(box):
    """The middle of a box (x0, y0, x1, y1)."""
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def inside(box, x, y):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


@dataclass
class Desktop:
    seed: int = 0
    size: float = 1.0
    banner_at: int | None = None
    dialog_at: int | None = None
    send_ms: int = 0
    t: int = 0
    values: dict = field(default_factory=lambda: dict.fromkeys(FIELDS, ""))
    focus: str | None = None
    status: str = ""
    sent: dict | None = None
    draft: str | None = None
    selected: bool = False

    def __post_init__(self):
        r, s = random.Random(self.seed), self.size
        self.row, self.gap, self.pad = round(18 * s), round(6 * s), round(8 * s)
        self.label_w, self.field_w = round(58 * s), round(r.randint(150, 220) * s)
        self.title, self.button_w = round(16 * s), round(52 * s)
        self.pitch = self.row + self.gap
        self.win_w = 2 * self.pad + self.label_w + self.field_w
        self.win_h = self.title + 2 * self.pad + 6 * self.pitch
        self.ox = r.randint(4, max(4, W - self.win_w - 4))
        self.oy = r.randint(4, max(4, H - self.win_h - 4))
        self.send_first, self.scroll, self.dialog = r.random() < 0.5, 0, "closed"
        self.font = ImageFont.load_default(size=max(5, round(11 * s)))
        self.until = self.before = None

    def shift(self):
        """How far the banner has pushed the form down, now."""
        if self.banner_at is None or self.t < self.banner_at:
            return 0
        return round(self.pitch * min(1.0, (self.t - self.banner_at) / BANNER_MS))

    def widgets(self):
        """Each widget's role and box (x0, y0, x1, y1) on the full screen, now, by name."""
        top, sh, right = self.oy + self.title, self.shift(), self.ox + self.win_w
        out = {"window": ("window", (self.ox, self.oy, right, self.oy + self.win_h))}
        if sh:
            out["banner"] = ("banner", (self.ox, top, right, top + sh))
        x, y = self.ox + self.pad + self.label_w, top + self.pad + sh - self.scroll
        for name, rows in zip(FIELDS, (1, 1, 2), strict=True):
            bottom = y + rows * self.row + (rows - 1) * self.gap
            out[name] = ("textbox", (x, y, x + self.field_w, bottom))
            y += rows * self.pitch
        order = ("Send", "Cancel") if self.send_first else ("Cancel", "Send")
        for i, name in enumerate(order):
            bx = x + i * (self.button_w + self.gap)
            out[name] = ("button", (bx, y, bx + self.button_w, y + self.row))
        if self.status:
            sx = x + 2 * (self.button_w + self.gap)
            out["status"] = ("status", (sx, y, x + self.field_w, y + self.row))
        if self.dialog == "open":
            s, (cx, cy) = self.size, centre(out["window"][1])
            dx, dy = round(90 * s), round(42 * s)
            box = (round(cx) - dx, round(cy) - dy, round(cx) + dx, round(cy) + dy)
            out["dialog"] = ("dialog", box)
            y, x0, x1 = box[1] + 2 * self.title, box[0] + self.pad, box[2] - self.pad
            out["Name"] = ("textbox", (x0, y, x1, y + self.row))
            out["OK"] = ("button", (x1 - self.button_w, box[3] - self.pad - self.row,
                                    x1, box[3] - self.pad))
        return out

    def tree(self):
        """The accessibility tree, flattened: one node per widget, in reading order. A widget
        keeps its id however the layout moves."""
        names = {"window": "New message", "banner": "Back online", "status": self.status,
                 "dialog": "Save a draft?"}
        nodes = []
        for name, (role, box) in self.widgets().items():
            node = {"id": IDS[name], "role": role, "name": names.get(name, name), "box": box}
            if role == "textbox":
                node["value"] = self.draft if name == "Name" else self.values[name]
            if role in ("textbox", "button"):
                node["focused"] = self.focus == name
            if name == "Send":
                node["enabled"] = self.until is None and self.sent is None
            nodes.append(node)
        return nodes

    def _fit(self, text, width):
        while text and self.font.getlength(text) > width:
            text = text[1:]                     # keep the end in view, as a text box does
        return text

    def _box(self, d, box, text, focused):
        d.rectangle(box, fill=PAPER, outline=BLUE if focused else (156, 163, 175),
                    width=2 if focused else 1)
        text = self._fit(text.replace("\n", " "), box[2] - box[0] - 8)
        if focused and self.selected and text:
            x0, y0 = box[0] + 4, box[1] + self.row // 2
            d.rectangle(d.textbbox((x0, y0), text, font=self.font, anchor="lm"),
                        fill=(191, 219, 254))
        d.text((box[0] + 4, box[1] + self.row // 2), text, fill=INK, font=self.font,
               anchor="lm")

    def render(self):
        """The full screen, as an RGB image."""
        img = Image.new("RGB", (W, H), (226, 232, 240))
        d, w, half, f = ImageDraw.Draw(img), self.widgets(), self.row // 2, self.font
        x0, y0, x1, _ = w["window"][1]
        d.rectangle(w["window"][1], fill=PAPER, outline=(148, 163, 184))
        for name in FIELDS:
            d.text((x0 + self.pad, w[name][1][1] + half), name, fill=INK, font=f, anchor="lm")
            self._box(d, w[name][1], self.values[name], self.focus == name)
        send = BLUE if self.until is None else (147, 197, 253)
        for name, fill, ink in (("Send", send, PAPER), ("Cancel", GREY, INK)):
            d.rectangle(w[name][1], fill=fill, outline=INK if self.focus == name else fill)
            d.text(centre(w[name][1]), name, fill=ink, font=f, anchor="mm")
        if "status" in w:
            box = w["status"][1]
            d.text((box[0], box[1] + half), self.status, fill=INK, font=f, anchor="lm")
        d.rectangle((x0, y0, x1, y0 + self.title), fill=(71, 85, 105))
        d.text((x0 + self.pad, y0 + self.title / 2), "New message", fill=PAPER, font=f,
               anchor="lm")
        if "banner" in w:
            box = w["banner"][1]
            d.rectangle(box, fill=(254, 240, 138))
            d.text((x0 + self.pad, box[3] - half), "Back online", fill=INK, font=f,
                   anchor="lm")
        if self.dialog == "open":
            img = Image.blend(img, Image.new("RGB", (W, H), (15, 23, 42)), 0.35)
            d, box = ImageDraw.Draw(img), w["dialog"][1]
            d.rectangle(box, fill=PAPER, outline=INK)
            d.text((box[0] + self.pad, box[1] + self.title), "Save a draft?", fill=INK,
                   font=f, anchor="lm")
            self._box(d, w["Name"][1], self.draft, self.focus == "Name")
            d.rectangle(w["OK"][1], fill=(22, 163, 74))
            d.text(centre(w["OK"][1]), "OK", fill=PAPER, font=f, anchor="mm")
        return img

    def screenshot(self, scale=1.0):
        """The screen as the agent receives it: scaled, each pixel an average of the area."""
        img = self.render()
        if scale == 1.0:
            return img
        return img.resize((round(W * scale), round(H * scale)), Image.Resampling.BOX)

    def act(self, action):
        """Do one action, a dict: click x y (or click id, a node of the tree), type text, key
        name (Tab, Enter, Escape, ctrl+a: select the text, which the next type replaces),
        scroll dy, wait ms. An action lands ACT_MS after it is asked for, the time to
        decide and send it, and the screen may change in between. Returns what it did."""
        kind = action.get("action")
        if kind == "wait":
            self._advance(int(action.get("ms", ACT_MS)))
            return f"waited {int(action.get('ms', ACT_MS))} ms"
        self._advance(ACT_MS)
        do = {"click": self._click, "type": self._type, "key": self._key,
              "scroll": self._scroll}.get(kind)
        return do(action) if do else f"unknown action {kind!r}"

    def _advance(self, ms):
        self.t += ms
        due = self.dialog_at is not None and self.t >= self.dialog_at
        if due and self.dialog == "closed":
            self.dialog, self.before, self.focus, self.draft = "open", self.focus, "Name", ""
            self.selected = False
        if self.until is not None and self.t >= self.until:
            self.status, self.sent, self.until = "Sent", dict(self.values), None

    def _click(self, action):
        w, modal = self.widgets(), self.dialog == "open"
        names = ("Name", "OK") if modal else (*FIELDS, "Send", "Cancel")
        if "id" in action:
            name = NAMES[action["id"] - 1] if 1 <= action["id"] <= len(NAMES) else None
            if name not in w or name not in (*TARGETS, "Name"):
                return f"no widget with id {action['id']}"
            return self._press(name) if name in names else "blocked by the dialog"
        x, y = action["x"], action["y"]
        if not (0 <= x < W and 0 <= y < H):
            return f"({x:.0f}, {y:.0f}) is outside the screen"
        below_title = y >= self.oy + self.title + self.shift()
        for name in names:
            if inside(w[name][1], x, y) and (modal or below_title):
                return self._press(name)
        return "blocked by the dialog" if modal else f"nothing at ({x:.0f}, {y:.0f})"

    def _press(self, name):
        if name in FIELDS or name == "Name":
            self.focus, self.selected = name, False
            return f"focus {name}"
        if name == "OK":
            return self._close()
        if name == "Cancel":
            self.values, self.focus = dict.fromkeys(FIELDS, ""), None
            return "form cleared"
        if self.until is not None or self.sent is not None:
            return "Send is disabled"
        if not self.values["To"]:
            return "not sent: To is empty"
        self.status, self.until = "Sending", self.t + self.send_ms
        self._advance(0)
        return "sending"

    def _close(self):
        self.dialog, self.focus, self.selected = "done", self.before, False
        return "dialog closed"

    def _type(self, action):
        if self.focus == "Name":
            self.draft = ("" if self.selected else self.draft) + action["text"]
        elif self.focus in FIELDS:
            old = "" if self.selected else self.values[self.focus]
            self.values[self.focus] = old + action["text"]
        else:
            return "nothing has the focus"
        self.selected = False
        return f"typed into {self.focus}"

    def _key(self, action):
        key = action["key"]
        if self.dialog == "open" and key in ("Enter", "Escape"):
            return self._close()
        if key == "Tab":
            order = ["Name", "OK"] if self.dialog == "open" else [
                n for n in self.widgets() if n in TARGETS]
            i = order.index(self.focus) + 1 if self.focus in order else 0
            self.focus = order[i % len(order)]
            return f"focus {self.focus}"
        if key == "Enter" and self.focus in ("Send", "Cancel"):
            return self._press(self.focus)
        if key == "ctrl+a" and (self.focus in FIELDS or self.focus == "Name"):
            self.selected = True
            return f"selected the text of {self.focus}"
        return f"{key}: nothing to do"

    def _scroll(self, action):
        self.scroll = max(0, min(self.pitch, self.scroll + int(action["dy"])))
        return f"scrolled to {self.scroll}"
