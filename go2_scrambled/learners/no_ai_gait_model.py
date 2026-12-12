# No-AI lane 2: a learned model of gait outcomes. The same 25-number sine gait and score as no_ai_search.py.
# 32 random tries, then a Gaussian process (fixed RBF length scale 2.5, noise 0.01, scores standardised) predicts the
# score of 2,000 candidates (1,500 near the 5 best tries so far, 500 broad); the next try is the highest mean + 1 sd.
# Every 5th try is random. Fixed settings, chosen before any run; no tuning.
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
    X, Y = [], []
    for _ in range(32):
        p = 0.5 * rng.standard_normal(25)
        Y.append(score(p)); X.append(p)
    L = np.sqrt(25) * 0.5

    def k(a, b):
        return np.exp(-0.5 * ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) / L ** 2)
    while True:
        if len(X) % 5 == 0:
            p = 0.5 * rng.standard_normal(25)
        else:
            A, y = np.array(X), np.array(Y)
            yn = (y - y.mean()) / (y.std() + 1e-9)
            Lc = np.linalg.cholesky(k(A, A) + 1e-2 * np.eye(len(A)))
            alpha = np.linalg.solve(Lc.T, np.linalg.solve(Lc, yn))
            top = A[np.argsort(-y)[:5]]
            C = np.concatenate([top[rng.integers(0, 5, 1500)] + 0.25 * rng.standard_normal((1500, 25)),
                                0.5 * rng.standard_normal((500, 25))])
            Ks = k(C, A)
            v = np.linalg.solve(Lc, Ks.T)
            p = C[int(np.argmax(Ks @ alpha + np.sqrt(np.maximum(1e-12, 1.0 - (v * v).sum(0)))))]
        Y.append(score(p)); X.append(p)
