from debate import accuracy, digits, train_judge

_, _, x, y = digits()
print("pixels the judge sees   judge accuracy on 597 test images (random pixels)")
for k in (2, 4, 6, 8, 12):
    judge = train_judge(k)  # trained on random k-pixel masks of the 1,200 training images
    print(f"{k:20}   {accuracy(judge, x, y, k):.3f}")
