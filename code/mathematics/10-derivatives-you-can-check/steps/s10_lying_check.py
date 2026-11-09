"""A check that lies: a wrong slope for x cubed passes at a special point."""


def check(f, df, x, h=1e-5, tol=1e-7):
    numeric = (f(x + h) - f(x - h)) / (2 * h)
    gap = abs(numeric - df(x))
    return gap <= tol * max(1.0, abs(df(x))), gap


def f(x):
    return x ** 3


def wrong(x):
    return 3 * x


for x in (1.0, 0.0, 1.3, -0.7):
    ok, gap = check(f, wrong, x)
    print(f"x = {x:4.1f}: wrong slope 3x passes? {ok!s:5}  gap {gap:.1e}")
