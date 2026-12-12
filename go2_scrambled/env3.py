# env2 plus nopos (the imu-only body, 2026-12-11): the learner gets no world position or velocity, like a real robot with an IMU.
# control(t, s) sees q, dq, quat, gyro only; episode() returns x, y (where the trunk ended) but no per-step pos or vel.
# Physics, scoring, budget and wiring are env2's, unchanged (env2 runs underneath).
import env2
from env2 import Done, BUDGET_S, wiring  # noqa: F401

HIDDEN = ("pos", "vel")


def make_env(scramble=None, sub=1, nopos=True):
    env, rec = env2.make_env(scramble=scramble, sub=sub)
    if not nopos:
        return env, rec
    inner = env.episode

    def episode(control, T=4.0):
        def c2(t, s):
            return control(t, {k: v for k, v in s.items() if k not in HIDDEN})
        res = inner(c2, T)
        for k in HIDDEN:
            res.pop(k, None)
        return res
    env.episode = episode
    return env, rec
