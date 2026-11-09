from lab.modern import band_mask

for window in (None, 3):
    print(f"window {window}: 1 = blocked")
    for row in band_mask(6, window).int().tolist():
        print("  " + " ".join(map(str, row)))
