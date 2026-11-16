from lab.genzoo import fashion_vae
from lab.images import load_fashion
from s02_first_stage import BETA, decode, encode
from s04_unscaled import judge, line

if __name__ == "__main__":
    x, vae = load_fashion()[2][:1000], fashion_vae(BETA)
    rebuilt = decode(vae, encode(vae, x))
    print(line("test images", judge(x)))
    print(line("the same, rebuilt", judge(rebuilt)))
    print(f"squared error of the rebuilds: {((rebuilt - x) ** 2).mean():.4f} per pixel")
