"""Two methods that do not differentiate the input: occlusion, the drop of the logit when
a 4 x 4 patch is blacked out, and Grad-CAM, the last convolution's channels weighted by
their mean gradient. Both drawn for test image 0, and compared with the gradient map on
100 images."""
from explain import data, draw, gradcam, gradient, occlusion, rank, summary, trained

model = trained()
_, _, vx, _ = data()
x = vx[:100]
c = model(x).argmax(1)
g = gradient(model, x, c)
for name, method in {"occlusion": occlusion, "Grad-CAM": gradcam}.items():
    m = method(model, x, c)
    print(f"{name} (rank correlation with the gradient map {summary(rank(m, g))}):")
    if m[0].abs().max() > 0:
        draw(m[0, 0])
    else:
        print("  image 0: every value of the map is 0")
