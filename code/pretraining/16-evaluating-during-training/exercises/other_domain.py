"""Exercise 5: the held-out-domain gap for a second domain, quantitative finance, left out of training."""
from _step import run

ns = run("s06_domain.py", replace=[('LEFT_OUT = "earth"', 'LEFT_OUT = "quant"')])
