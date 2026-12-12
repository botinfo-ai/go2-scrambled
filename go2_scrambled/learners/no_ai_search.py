# No-AI lane 1: a random search over a sine gait of 25 numbers,
# 24 tries a generation, rank-weighted mean update, step 0.5. Same score: x - 0.5|y| - 2 if fell - 10 x non-foot share.
import numpy as np


def learn(env, seed):
    Q0 = env.home_q

    def gait(p):
        f, amp, ph = 1.0 + 2.0 / (1 + np.exp(-p[0])), 0.5 * np.tanh(p[1:13]), p[13:25]
        return lambda t, s: {"q_des": Q0 + amp * np.sin(2 * np.pi * f * t + ph), "kp": 40.0, "kd": 1.0}

    def score(p):
        r = env.episode(gait(p), 4.0)
        return r["x"] - 0.5 * abs(r["y"]) - (2.0 if r["fell"] else 0.0) - 10.0 * r["nonfoot_steps"] / r["steps"]
    rng = np.random.default_rng(seed)
    mu, sig, P = np.zeros(25), 0.5, 24
    for g in range(60):
        eps = rng.standard_normal((P, 25))
        cand = mu + sig * eps
        sc = np.array([score(c) for c in cand])
        rk = np.argsort(np.argsort(-sc))
        w = np.maximum(0, np.log(P / 2 + 1) - np.log(rk + 1))
        w /= w.sum()
        mu = mu + sig * (w @ eps)
