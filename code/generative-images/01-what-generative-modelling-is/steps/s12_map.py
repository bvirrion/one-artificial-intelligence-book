FAMILIES = {  # family: (chapters, likelihood, sampling, hidden variable)
    "kernels and mixtures": ("1", "exact", "one pass", "component"),
    "autoregressive": ("2", "exact", "one value at a time", "none"),
    "variational autoencoder": ("3, 4, 6", "lower bound", "one pass", "small code"),
    "normalising flow": ("5", "exact", "one pass", "data-sized"),
    "adversarial network": ("7, 8, 11", "none", "one pass", "small code"),
    "energy-based": ("9", "up to a constant", "Markov chain", "none"),
    "score and diffusion": (
        "10, 12-14, 17",
        "bound; exact by ODE",
        "many steps",
        "noise",
    ),
    "flow matching": ("15, 16", "exact by ODE", "many, then few steps", "noise"),
    "latent diffusion": ("19-26", "bound", "many steps in a code", "small code"),
}

if __name__ == "__main__":
    print(f"{'family':23} {'chapters':13} {'likelihood':19} {'sampling':20} hidden")
    for name, (chapters, likelihood, sampling, hidden) in FAMILIES.items():
        print(f"{name:23} {chapters:13} {likelihood:19} {sampling:20} {hidden}")
