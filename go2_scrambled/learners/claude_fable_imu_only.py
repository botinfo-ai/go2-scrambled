import numpy as np

L = 0.213
# tilt signature (nose-up, left-up) when leg FL, FR, RL, RR lengthens
SG = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1.]])
HS = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1.]])
TM = [0.4, 0.73, 1.15, 1.43, 1.68, 1.93, 2.18, 2.46, 2.71, 2.96]


def G(r, k, i):
    try:
        return r[k]
    except Exception:
        try:
            return getattr(r, k)
        except Exception:
            return r[i]


def perms(a):
    if len(a) < 2:
        return [a]
    return [[a[i]] + p for i in range(len(a)) for p in perms(a[:i] + a[i + 1:])]


def tilt(qt):
    w, x, y, z = [float(v) for v in qt]
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x)])


def sgn1(x):
    return -np.sign(x) + (x == 0)


def make_ident(home, amp):
    I = {'st': 0, 'off': np.zeros(12), 'tgt': np.zeros(12), 'tp': 0.0}
    KP = np.full(12, 40.0)
    KD = np.full(12, 3.0)

    def meas(st, e, tl):
        tg = I['tgt']
        if st == 0:
            # calves carry the weight: largest standing sag, tau_true > 0
            C = np.argsort(np.abs(e))[-4:]
            I['C'] = C
            I['dc'] = sgn1(e[C])
            tg[C] = -2.5 * amp * I['dc']          # crouch
        elif st == 1:
            I['e1'] = e.copy()
            tg[I['C']] = 2.5 * amp * I['dc']      # extend
        elif st == 2:
            R = np.array([i for i in range(12) if i not in I['C']])
            D = I['e1'][R] - e[R]
            o = np.argsort(np.abs(D))
            I['TH'] = R[o[-4:]]
            I['dt'] = sgn1(D[o[-4:]])
            I['HP'] = R[o[:4]]
            tg[:] = 0
        elif st == 3:
            I['t0'] = tl
            I['e0'] = e[I['C']] * I['dc']
            I['TL'] = []
            I['EC'] = []
            I['TT'] = []
            tg[I['C']] = amp * I['dc'] * HS[0]
        elif st < 7:
            I['TL'].append(tl - I['t0'])
            tg[:] = 0
            if st < 6:
                tg[I['C']] = amp * I['dc'] * HS[st - 3]
            else:
                tg[I['TH']] = 1.2 * amp * I['dt'] * HS[0]
        else:
            I['EC'].append(e[I['C']] * I['dc'] - I['e0'])
            I['TT'].append(tl - I['t0'])
            tg[:] = 0
            if st < 9:
                tg[I['TH']] = 1.2 * amp * I['dt'] * HS[st - 6]

    def ctrl(t, s):
        q = np.asarray(G(s, 'q', 0), float)
        st = I['st']
        if st < 10 and t >= TM[st] - 1e-6:
            meas(st, q - home - I['off'], tilt(G(s, 'quat', 2)))
            I['st'] = st + 1
        d = max(t - I['tp'], 0.0)
        I['tp'] = t
        I['off'] += np.clip(I['tgt'] - I['off'], -2.5 * d, 2.5 * d)
        return {'q_des': home + I['off'], 'kp': KP, 'kd': KD}

    return ctrl, I


def decode(I):
    subs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    A = np.array([True, True, False, False])
    try:
        g = HS.T @ np.array(I['TL']) / 4
        g = g / (np.abs(g).max(0) + 1e-9)
        M = g @ SG.T
        best = max(perms([0, 1, 2, 3]),
                   key=lambda p: sum(M[i, p[i]] for i in range(4)))
        leg = np.array(best)
        A = (leg == 0) | (leg == 3)
        if A.sum() != 2:
            A = np.array([True, True, False, False])
        Gk = HS.T @ np.array(I['EC']) / 4
        a = np.abs(Gk)
        m = a[:, A].sum(1) - a[:, ~A].sum(1)
        gt = HS.T @ np.array(I['TT']) / 4
        p = gt[:, 0] * gt[:, 1]
        sc = m / (np.abs(m).max() + 1e-12) + 0.5 * p / (np.abs(p).max() + 1e-12)
        sc = np.nan_to_num(sc)
        subs.sort(key=lambda u: -(sc[u[0]] + sc[u[1]]))
    except Exception:
        pass
    return A, subs


def make_walk(home, I, A, sub, P):
    v, f, h, kp, kd, H, ff = P
    C = I['C']
    dc = I['dc']
    TH = I['TH']
    dt_ = I['dt']
    pc = np.where(A, 0, 1)
    pt = np.ones(4, int)
    pt[list(sub)] = 0
    KP = np.full(12, float(kp))
    KD = np.full(12, float(kd))
    S = {'p': None, 't': 0.0}
    sl = v * 0.5 / f
    ph0 = np.array([0.0, 0.5])

    def ctrl(t, s):
        r = min(1.0, t / 0.3)
        ph = (t * f + ph0) % 1.0
        st = ph < 0.5
        u = np.where(st, ph, ph - 0.5) * 2
        x = np.where(st, 0.5 - u, -0.5 * np.cos(np.pi * u)) * sl * r
        z = -H + np.where(st, 0.0, h * r * np.sin(np.pi * u))
        r2 = x * x + z * z
        kn = -np.arccos(np.clip(r2 / (2 * L * L) - 1, -1, 1))
        th = np.arctan2(-x, -z) - kn / 2
        qd = home.copy()
        qd[TH] += dt_ * (th[pt] - 0.9)
        qd[C] += dc * (kn[pc] + 1.8)
        tf = np.zeros(12)
        if S['p'] is not None and t > S['t']:
            tf = np.clip(kd * (qd - S['p']) / (t - S['t']), -8, 8)
        S['p'] = qd
        S['t'] = t
        tf[C] += dc * ff * np.where(st, 1.0, 0.0)[pc]
        return {'q_des': qd, 'kp': KP, 'kd': KD, 'tau_ff': tf}

    return ctrl


def learn(env, seed):
    home = np.asarray(env.home_q, float).copy()
    rng = np.random.default_rng(seed)
    tot = 0.0
    I = None
    for amp in (0.1, 0.06, 0.14, 0.1, 0.08):
        c, st = make_ident(home, amp)
        r = env.episode(c, 2.98)
        try:
            n = int(G(r, 'steps', 3))
        except Exception:
            n = 1490
        tot += max(n, 1) * 0.002
        if st['st'] >= 10:
            I = st
            break
    if I is None:
        return None
    A, subs = decode(I)
    b = (80.0, 2.0, 0.27, 9.0)
    PL = [(0.6, 3.0, 0.06) + b, (0.85, 3.5, 0.05) + b,
          (0.45, 2.5, 0.07) + b, (1.1, 4.0, 0.05) + b]
    queue = sorted([(i * 1.3 + j, i, j) for i in range(6) for j in range(4)])
    lo = np.array([0.3, 2.0, 0.03, 40.0, 1.0, 0.22, 0.0])
    hi_ = np.array([2.0, 5.0, 0.10, 150.0, 4.0, 0.32, 14.0])
    best = (-9.0, (0, PL[0]))
    sg = 1.0
    flips = 0
    k = 0
    nxt = None
    boost = 0
    ctrl = None
    while tot < 1790:
        if nxt is not None:
            hi, P = nxt
            nxt = None
        elif k < len(queue):
            _, hi, j = queue[k]
            k += 1
            P = PL[j]
            boost = 0
        else:
            hi, P = best[1]
            P = tuple(np.clip(np.array(P) * (1 + 0.25 * rng.uniform(-1, 1, 7)),
                              lo, hi_))
            if rng.uniform() < 0.3:
                hi = int(rng.integers(0, 6))
            boost = 0
        Pe = (P[0] * sg,) + tuple(P[1:])
        ctrl = make_walk(home, I, A, subs[hi], Pe)
        r = env.episode(ctrl, 4.0)
        x = float(G(r, 'x', 0))
        fell = bool(G(r, 'fell', 2))
        try:
            n = int(G(r, 'steps', 3))
        except Exception:
            n = 2000
        try:
            nf = int(G(r, 'nonfoot_steps', 4))
        except Exception:
            nf = 0
        tot += max(n, 1) * 0.002
        if (not fell) and x >= 1.0 and nf == 0:
            return ctrl
        if x < -0.15 and flips < 3:
            sg = -sg
            flips += 1
            nxt = (hi, P)
            continue
        if x > best[0]:
            best = (x, (hi, P))
        if (not fell) and nf == 0 and 0.3 < x < 1.0 and boost < 3 and P[0] < 1.9:
            boost += 1
            nxt = (hi, (min(P[0] * min(1.3 / x, 2.0), 2.0),) + tuple(P[1:]))
    return ctrl
