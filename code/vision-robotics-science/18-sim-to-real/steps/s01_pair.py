"""The simulator pair: the same torques, pushing one way for 0.5 s and the other for 0.5 s,
from the same start near the bottom, in 'sim' and in 'real'. Both are simulators."""
import numpy as np
from pair import Pendulums, sim
from robot import real

torques = np.where((np.arange(60) // 10) % 2 == 0, 2.0, -2.0)
for name, params in (("sim", sim()), ("real", real())):
    env = Pendulums(params, [0])
    env.state[:] = [[np.pi - 0.1, 0.0]]
    path = []
    for k, torque in enumerate(torques):
        env.step([torque])
        if (k + 1) % 10 == 0:
            path.append(np.degrees(env.state[0, 0]))
    print(f"{name:4s}: angle at 0.5, 1.0, ... 3.0 s: " + ", ".join(f"{a:6.1f}" for a in path))
