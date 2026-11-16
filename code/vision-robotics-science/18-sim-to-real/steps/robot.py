"""The 'real' robot of ch. 18: a simulator with parameters the policies never see. The code
that identifies the robot calls real() only to run it, never to read its fields.

    real() -> Params, the robot's hidden parameters
"""

from pair import Params


def real():
    return Params(mass=1.15, viscous=0.26, coulomb=0.2, delay=0.02, noise=0.1)
