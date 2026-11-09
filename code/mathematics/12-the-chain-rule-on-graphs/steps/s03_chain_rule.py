def loss(w, b):
    x, y = 2.0, 1.0
    u = w * x
    v = u + b
    e = v - y
    return e * e


h = 1e-6
print("slope in w:", (loss(3.0 + h, 1.0) - loss(3.0 - h, 1.0)) / (2 * h))
print("slope in b:", (loss(3.0, 1.0 + h) - loss(3.0, 1.0 - h)) / (2 * h))

x, e = 2.0, 6.0
dL_de = 2 * e
de_dv = 1.0
dv_du = 1.0
du_dw = x
print("chain rule:", dL_de * de_dv * dv_du * du_dw)
