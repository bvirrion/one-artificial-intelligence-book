import torch
from lab.genzoo import fashion_classifier
from s10_style import Z, trained

if __name__ == "__main__":
    G, _, _ = trained()
    reader, g = fashion_classifier(), torch.Generator().manual_seed(6)
    with torch.no_grad():
        wa, wb = (G.mapping(torch.randn(500, Z, generator=g)) for _ in range(2))
        a, b = G.synthesise([wa, wa, wa]), G.synthesise([wb, wb, wb])
        ca, cb = reader.probs(a).argmax(1), reader.probs(b).argmax(1)
        differ = ca != cb
        print(f"pairs the reader puts in two different classes: {int(differ.sum())}")
        print("styles (7x7, 14x14, 28x28)  class of A  class of B  closer in pixels to A")
        for name, ws in (("A, B, B", [wa, wb, wb]), ("A, A, B", [wa, wa, wb]),
                         ("B, A, A", [wb, wa, wa])):
            x = G.synthesise(ws)
            c = reader.probs(x).argmax(1)[differ]
            near_a = ((x - a).abs().mean((1, 2, 3)) < (x - b).abs().mean((1, 2, 3))).float()
            print(f"{name:27s} {(c == ca[differ]).float().mean():10.3f}"
                  f" {(c == cb[differ]).float().mean():11.3f} {near_a.mean():21.3f}")
