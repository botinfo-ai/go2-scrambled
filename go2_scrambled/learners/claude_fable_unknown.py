import numpy as np, time, itertools


def _g(o, k, i=None):
    try:
        return o[k]
    except Exception:
        v = getattr(o, k, None)
        if v is None and i is not None:
            try:
                v = o[i]
            except Exception:
                v = None
        return v


def learn(env, seed):
    rng = np.random.default_rng(seed)
    c0 = time.process_time()
    home = np.array(_g(env, 'home_q'), float).ravel()
    n = home.size
    tm = np.abs(np.array(_g(env, 'tau_max'), float).ravel()) * np.ones(n)
    tm = np.where(np.isfinite(tm) & (tm > 1e-6), tm, 30.0)
    G = {'kp': np.clip(4.0 * tm, 40.0, 900.0), 'kd': np.clip(0.04 * tm, 0.4, 12.0), 'sim': 0.0}

    def obs(s):
        q = np.array(_g(s, 'q', 0), float).ravel()
        dq = np.array(_g(s, 'dq', 1), float).ravel()
        qu = np.array(_g(s, 'quat', 2), float).ravel()
        p = np.array(_g(s, 'pos', 4), float).ravel()
        return q, dq, qu, p

    def pd(q, dq, qd, ks=1.0):
        # own PD sent as feed-forward torque; q_des = q makes the env's kp term vanish
        tau = np.clip(ks * G['kp'] * (qd - q) - G['kd'] * dq, -tm, tm)
        return {'q_des': q.copy(), 'kp': 1e-9, 'kd': 1e-9, 'tau_ff': tau}, tau

    def track(st, t, p):
        if 't0' not in st:
            st['t0'] = float(t)
            st['x0'] = float(p[0])
            st['y0'] = float(p[1])
        tt = float(t) - st['t0']
        st['t'] = tt
        st['x'] = float(p[0]) - st['x0']
        st['y'] = float(p[1]) - st['y0']
        return tt

    def run(ctrl, st):
        try:
            r = env.episode(ctrl, 4.0)
        except Exception:
            return None
        if isinstance(r, (tuple, list)):
            v = (list(r[:5]) + [None] * 5)[:5]
        else:
            v = [_g(r, k) for k in ('x', 'y', 'fell', 'steps', 'nonfoot_steps')]
        tl = st.get('t', 0.0)
        try:
            x = st.get('x', 0.0) if v[0] is None else float(v[0])
            y = st.get('y', 0.0) if v[1] is None else float(v[1])
            fell = (tl < 3.9) if v[2] is None else bool(v[2])
            nf = 0 if v[4] is None else int(v[4])
        except Exception:
            x, y, fell, nf = st.get('x', 0.0), st.get('y', 0.0), tl < 3.9, 0
        G['sim'] += tl + 0.002
        ok = (not fell) and x >= 1.0 and nf == 0 and tl >= 3.9
        return dict(x=x, y=y, fell=fell, nf=nf, tl=tl, ok=ok)

    # ---------------- identification ----------------
    W, T0, D = 0.6, 0.4, 0.06

    def probe(ms):
        L = {'t': [], 'Y': [], 'u': []}
        st = {}

        def ctrl(t, s):
            q, dq, qu, p = obs(s)
            tt = track(st, t, p)
            qd = home.copy()
            k = int(np.floor((tt - T0) / W))
            if 0 <= k < len(ms):
                qd[ms[k]] += D * np.sin(np.pi * (tt - T0 - k * W) / W) ** 2
            out, tau = pd(q, dq, qd)
            sg = 1.0 if qu[0] >= 0 else -1.0
            L['t'].append(tt)
            L['Y'].append(np.concatenate([p[:3], [2 * sg * qu[1], 2 * sg * qu[2]], q]))
            L['u'].append(tau)
            return out

        r = run(ctrl, st)
        return r, np.array(L['t']), np.array(L['Y']), np.array(L['u'])

    def identify():
        R = np.zeros((n, 5 + n))
        ts = np.zeros(n)
        h0 = 0.3
        good = True
        for e, ms in enumerate((list(range(0, n // 2)), list(range(n // 2, n)))):
            r, t, Y, U = probe(ms)
            if r is None or len(t) < 50:
                return None
            good = good and (not r['fell'])
            if e == 0:
                h0 = float(Y[0, 2])
                m = (t > 0.25) & (t < T0)
                if m.any():
                    ts = U[m].mean(0)
            for k, j in enumerate(ms):
                m = (t >= T0 + k * W) & (t < T0 + (k + 1) * W)
                if m.sum() < 30:
                    continue
                tt = (t[m] - T0 - k * W) / W
                p = np.sin(np.pi * tt) ** 2
                y = Y[m]
                a0 = y[:5].mean(0)
                a1 = y[-5:].mean(0)
                b = a0[None, :] + np.outer(tt, a1 - a0)
                R[j] = ((y - b) * p[:, None]).sum(0) / (p * p).sum()
        return R, ts, h0, good

    ident = identify()
    if ident is None:
        return None
    if not ident[3]:
        G['kp'] = G['kp'] * 0.5
        G['kd'] = G['kd'] * 0.7
        i2 = identify()
        if i2 is not None:
            ident = i2
    R, ts, h0, _ = ident
    h0 = float(np.clip(h0, 0.18, 0.75))
    X, Yl, Z, RO, PI = (R[:, i] for i in range(5))
    DQ = np.abs(R[:, 5:])

    def nz(a):
        return a / (np.abs(a).max() + 1e-12)

    u = np.unique(np.round(tm, 3))
    pri = np.zeros(n)
    if len(u) >= 2:
        pm = tm > 0.5 * (u[-1] + u[-2])
        if pm.sum() == 4:
            pri = pm.astype(float)
    sa = (np.abs(Yl) - np.abs(X)) / (np.abs(R[:, :2]).max() + 1e-12) - pri
    abd = np.argsort(-sa)[:4]
    rest = np.array([j for j in range(n) if j not in abd])
    sk = nz(np.abs(ts[rest] / tm[rest])) + nz(np.abs(RO[rest])) + nz(np.abs(Z[rest])) + 1.5 * pri[rest]
    o = np.argsort(-sk)
    knees = rest[o[:4]]
    hips = rest[o[4:8]]

    fk = np.where(np.abs(ts[knees]) > 0.04 * tm[knees], -np.sign(ts[knees]), -np.sign(Z[knees]))
    fk[fk == 0] = 1.0
    sh = np.sign(X[hips])
    sh[sh == 0] = 1.0
    c = RO[knees] * PI[knees]
    kc = np.ones(4, int)
    kc[np.argsort(c)[:2]] = 0
    ksd = np.where(fk * RO[knees] < 0, 1.0, -1.0)

    C = np.zeros((4, 4))
    for a, hj in enumerate(hips):
        for b, kj in enumerate(knees):
            C[a, b] = DQ[kj, hj] / (DQ[kj, hips].max() + 1e-12) + DQ[hj, kj] / (DQ[hj, knees].max() + 1e-12)
    perms = sorted(itertools.permutations(range(4)), key=lambda p: -sum(C[a, p[a]] for a in range(4)))
    structs = []
    seen = set()
    for p in perms:
        hc = tuple(int(kc[p[a]]) for a in range(4))
        if hc not in seen:
            seen.add(hc)
            structs.append((hc, [float(ksd[p[a]]) for a in range(4)]))

    # ---------------- gait ----------------
    def mk(P, st):
        hc, hs = structs[P['st'] % len(structs)]
        tg, sw = P['tg'], P['sw']
        A = min(0.4, P['v'] * (1 - sw) * tg / (2 * h0))
        B = P['B']

        def ctrl(t, s):
            q, dq, qu, p = obs(s)
            tt = track(st, t, p)
            g = min(1.0, tt / 0.4)
            qd = home.copy()
            yaw = np.arctan2(2 * (qu[0] * qu[3] + qu[1] * qu[2]), 1 - 2 * (qu[2] ** 2 + qu[3] ** 2))
            for a in range(4):
                ph = (tt / tg + 0.5 * hc[a]) % 1.0
                f = -np.cos(np.pi * ph / sw) if ph < sw else 1 - 2 * (ph - sw) / (1 - sw)
                sc_ = 1 + float(np.clip(hs[a] * P['ky'] * yaw, -0.4, 0.4))
                qd[hips[a]] -= P['fl'] * sh[a] * A * g * f * sc_
                ph = (tt / tg + 0.5 * kc[a]) % 1.0
                if ph < sw:
                    qd[knees[a]] += fk[a] * B * g * np.sin(np.pi * ph / sw) ** 2
            return pd(q, dq, qd, P['ks'])[0]

        return ctrl

    def score(r):
        return r['x'] - ((1.5 * (1 - r['tl'] / 4.0) + 0.5) if r['fell'] else 0.0) - 0.3 * (r['nf'] > 0)

    def mut(b):
        P = dict(b[1])
        r = b[2]
        if (not r['fell']) and 0.25 < r['x'] < 1.0 and rng.random() < 0.7:
            P['v'] = float(min(1.3, P['v'] * min(1.8, 1.3 / r['x'])))
            if abs(r['y']) > 0.25 and rng.random() < 0.5:
                P['ky'] = 0.0 if P['ky'] else 1.5
        else:
            P['v'] = float(np.clip(P['v'] * np.exp(0.25 * rng.normal()), 0.25, 1.3))
            P['tg'] = float(np.clip(P['tg'] * np.exp(0.15 * rng.normal()), 0.25, 0.7))
            P['B'] = float(np.clip(P['B'] * np.exp(0.2 * rng.normal()), 0.2, 0.8))
            P['sw'] = float(np.clip(P['sw'] + 0.03 * rng.normal(), 0.35, 0.55))
            P['ks'] = float(np.clip(P['ks'] * np.exp(0.15 * rng.normal()), 0.5, 1.5))
            if rng.random() < 0.2:
                P['ky'] = 0.0 if P['ky'] else 1.5
            if rng.random() < 0.15:
                P['st'] = int(rng.integers(len(structs)))
            if rng.random() < 0.07:
                P['fl'] = -P['fl']
        return P

    P0 = dict(v=0.5, tg=float(np.clip(0.73 * np.sqrt(h0), 0.3, 0.6)), B=0.45, sw=0.45,
              ky=0.0, ks=1.0, fl=1, st=0)
    queue = [P0]
    best = None
    it = 0
    while G['sim'] < 1790.0 and time.process_time() - c0 < 520.0:
        P = queue.pop(0) if queue else mut(best)
        st = {}
        ctrl = mk(P, st)
        r = run(ctrl, st)
        if r is None:
            break
        if r['ok']:
            return ctrl
        sc = score(r)
        if best is None or sc > best[0]:
            best = (sc, P, r)
        if it == 0 and sc < 0.4:
            alt = [dict(P0, st=k) for k in range(1, len(structs))]
            slow = [dict(P0, v=0.35, B=0.35, tg=P0['tg'] * 0.85)]
            back = [dict(P0, fl=-1)]
            queue = (back + slow + alt) if r['x'] < -0.3 else (slow + alt + back)
        it += 1
    return mk(best[1], {}) if best is not None else None
