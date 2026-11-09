import torch
from s01_detector import spread
from s01_views import textures
from s02_simsiam import trained
from s05_probe import probe
from torch import nn


def patches(x, size=4):
    """(n, 3, 32, 32) images to (n, 64, 48): 64 patches of 4 x 4 pixels in three colours."""
    n, c, side, _ = x.shape
    k = side // size
    x = x.reshape(n, c, k, size, k, size).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(n, k * k, c * size * size)


class MAE(nn.Module):
    def __init__(self, width=64, depth=3, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.embed, self.out = nn.Linear(48, width), nn.Linear(width, 48)
        self.position = nn.Parameter(0.02 * torch.randn(1, 64, width))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.decoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)

    def encode(self, tokens, keep):
        """Embed every patch, keep the patches listed in keep, run the encoder on them."""
        z = self.embed(tokens) + self.position
        return self.encoder(torch.gather(z, 1, keep[..., None].expand(-1, -1, z.shape[2])))

    def forward(self, x):
        """The features a probe reads: every patch encoded, then averaged."""
        tokens = patches(x)
        return self.encode(tokens, torch.arange(64).expand(len(x), -1)).mean(1)

    def rebuild(self, x, ratio, gen):
        """Hide a share `ratio` of the patches; rebuild all of them from the rest."""
        tokens = patches(x)
        n, k, width = len(x), tokens.shape[1], self.position.shape[2]
        keep = torch.rand(n, k, generator=gen).argsort(1)[:, :round(k * (1 - ratio))]
        z, where = self.encode(tokens, keep), keep[..., None].expand(-1, -1, width)
        full = self.mask_token.expand(n, k, -1).scatter(1, where, z)
        hidden = torch.ones(n, k, dtype=torch.bool).scatter(1, keep, False)
        return self.out(self.decoder(full + self.position)), tokens, hidden


def mae_loss(rebuilt, tokens, hidden, hidden_only=True):
    error = (rebuilt - tokens).pow(2).mean(2)  # one number per patch
    return error[hidden].mean() if hidden_only else error.mean()


def mae(config, x, monitor):
    model = MAE(seed=config["seed"])
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    gen, losses = torch.Generator().manual_seed(config["seed"]), []
    for _ in range(config["steps"]):
        images = x[torch.randint(len(x), (config["batch"],), generator=gen)]
        loss = mae_loss(*model.rebuild(images, config["ratio"], gen), config["hidden_only"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return {"mae": model}, losses


def trained_mae(ratio=0.75, hidden_only=True):
    settings = {"ratio": ratio, "hidden_only": hidden_only, "lr": 1e-3}
    state, record = trained(trainer="s08_mae:mae", **settings)
    model = MAE()
    model.load_state_dict(state["mae"])
    return model.eval(), record


def scores(model, ratio=0.75):
    """Error on the hidden patches of 500 new images, and of each image's mean colour."""
    x, _ = textures(500, seed=5)
    with torch.no_grad():
        rebuilt, tokens, hidden = model.rebuild(x, ratio, torch.Generator().manual_seed(1))
        seen = tokens.masked_fill(hidden[..., None], float("nan")).unflatten(2, (3, 16))
        colour = seen.nanmean((1, 3), keepdim=True).expand_as(seen).flatten(2)
    return mae_loss(rebuilt, tokens, hidden).item(), mae_loss(colour, tokens, hidden).item()


if __name__ == "__main__":
    model, record = trained_mae()
    print(f"MAE, 75% of patches hidden, 1000 steps in {record['seconds']:.0f} s")
    error, guess = scores(model)
    print(f"error on hidden patches {error:.4f}; each image's mean colour {guess:.4f}")
    x, _ = textures(500, seed=5)
    for name, net in (("untrained", MAE()), ("trained", model)):
        with torch.no_grad():
            detector = spread(net.eval()(x))
        print(f"{name:9s} probe {probe(net):.3f}, spread of its features {detector:.4f}")
