from s06_cfg import measure

if __name__ == "__main__":
    print("model           scale   all  colour  place  spread (px)")
    for name in ("text", "text-no-dropout"):
        for scale in (1.0, 3.0):
            p, spread, _ = measure(scale, name=name)
            print(f"{name:15} {scale:5.1f}  {p['all']:.3f}  {p['colour']:.3f}"
                  f"  {p['place']:.3f}  {spread:11.2f}")
