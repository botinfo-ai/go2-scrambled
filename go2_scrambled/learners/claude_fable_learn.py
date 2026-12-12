import time
import numpy as np

L_ = 0.213                                   # thigh / calf length
D_ = 0.0955                                  # hip abduction offset
SG = np.array([1.0, -1.0, 1.0, -1.0])        # FL FR RL RR : left = +1
HX = np.array([0.1934, 0.1934, -0.1934, -0.1934])
HY = SG * (0.0465 + D_)
OFF = np.array([0.0, 0.5, 0.5, 0.0])         # trot: FL+RR, FR+RL
MG = 15.2 * 9.81

BASE = dict(v=0.6, P=0.40, duty=0.55, h=0.28, hsw=0.08, kp=80.0, kd=2.0,
            ff=0.7, kvx=0.10, kvy=0.12, katt=0.5, kyaw=1.0, t0=0.1, ramp=0.6)
LO = dict(v=0.3, P=0.26, duty=0.5, h=0.22, hsw=0.04, kp=30.0, kd=0.8,
          ff=0.0, kvx=0.0, kvy=0.0, katt=0.0, kyaw=0.0, t0=0.05, ramp=0.3)
HI = dict(v=1.5, P=0.60, duty=0.65, h=0.33, hsw=0.12, kp=140.0, kd=4.0,
          ff=1.0, kvx=0.25, kvy=0.25, katt=1.0, kyaw=2.0, t0=0.3, ramp=1.2)


def _ik(px, py, pz, sd):
    lz = np.sqrt(max(py * py + pz * pz - D_ * D_, 1e-4))
    th0 = np.arctan2(py, -pz) - np.arctan2(sd, lz)
    L = min(max(np.sqrt(px * px + lz * lz), 0.10), 0.415)
    ck = min(max((2 * L_ * L_ - L * L) / (2 * L_ * L_), -1.0), 1.0)
    th2 = -(np.pi - np.arccos(ck))
    th1 = np.arctan2(-px, lz) - 0.5 * th2
    return th0, th1, th2


def make_control(p):
    st = dict(x=np.zeros(4), y=np.zeros(4), xs=np.zeros(4), ys=np.zeros(4),
              sw=np.zeros(4, bool), tl=None, vx=0.0, vy=0.0)
    kp = np.full(12, p['kp'])
    kd = np.full(12, p['kd'])
    P, duty = p['P'], p['duty']

    def control(t, s):
        if st['tl'] is None or t < st['tl']:
            st['x'][:] = 0; st['y'][:] = 0; st['sw'][:] = False
            st['vx'] = 0.0; st['vy'] = 0.0; st['tl'] = t
        dt_ = min(max(t - st['tl'], 0.0), 0.02)
        st['tl'] = t
        w, x, y, z = [float(a) for a in np.asarray(s['quat'])[:4]]
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(min(max(2 * (w * y - x * z), -1.0), 1.0))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        vel = np.asarray(s['vel'], float)
        cy, sy = np.cos(yaw), np.sin(yaw)
        vxb = cy * vel[0] + sy * vel[1]
        vyb = -sy * vel[0] + cy * vel[1]
        st['vx'] += 0.06 * (vxb - st['vx'])
        st['vy'] += 0.06 * (vyb - st['vy'])
        wz = float(np.asarray(s['gyro'])[2])
        turn = min(max(p['kyaw'] * yaw + 0.15 * p['kyaw'] * wz, -0.3), 0.3)
        sp, sr = np.sin(pitch), np.sin(roll)

        qd = np.zeros(12)
        tf = np.zeros(12)
        tg = t - p['t0']
        walking = tg >= 0.0
        vc = p['v'] * min(1.0, max(tg, 0.0) / p['ramp']) if walking else 0.0
        for i in range(4):
            zl = 0.0
            vleg = vc * (1.0 + SG[i] * turn)
            if not walking:
                Fz = p['ff'] * MG / 4.0
            else:
                ph = (tg / P + OFF[i]) % 1.0
                if ph < duty:                               # stance
                    st['sw'][i] = False
                    st['x'][i] = max(st['x'][i] - vleg * dt_, -0.16)
                    e = 0.15 * duty
                    wdw = min(1.0, ph / e, (duty - ph) / e)
                    Fz = p['ff'] * MG / 2.0 * max(wdw, 0.0)
                else:                                       # swing
                    if not st['sw'][i]:
                        st['sw'][i] = True
                        st['xs'][i] = st['x'][i]
                        st['ys'][i] = st['y'][i]
                    ps = (ph - duty) / (1.0 - duty)
                    c = ps - np.sin(2 * np.pi * ps) / (2 * np.pi)
                    xt = 0.5 * vleg * P * duty + min(max(p['kvx'] * (st['vx'] - vc), -0.06), 0.06)
                    xt = min(max(xt, -0.12), 0.16)
                    yt = min(max(p['kvy'] * st['vy'], -0.05), 0.05)
                    st['x'][i] = st['xs'][i] + (xt - st['xs'][i]) * c
                    st['y'][i] = st['ys'][i] + (yt - st['ys'][i]) * c
                    zl = p['hsw'] * np.sin(np.pi * ps) ** 2
                    Fz = 0.0
            hoff = -HX[i] * sp + HY[i] * sr                 # hip height deviation
            hz = p['h'] - min(max(p['katt'] * hoff, -0.03), 0.03) - zl
            hz = min(max(hz, 0.12), 0.40)
            px, py = st['x'][i], SG[i] * D_ + st['y'][i]
            a0, a1, a2 = _ik(px, py, -hz, SG[i] * D_)
            a0 = min(max(a0, -0.9), 0.9)
            a1 = min(max(a1, -0.4), 2.5)
            a2 = min(max(a2, -2.6), -0.9)
            qd[3 * i:3 * i + 3] = (a0, a1, a2)
            if Fz > 0.0:
                c0 = np.cos(a0)
                tf[3 * i] = -Fz * py
                tf[3 * i + 1] = Fz * px * c0
                tf[3 * i + 2] = -Fz * c0 * L_ * np.sin(a1 + a2)
        np.clip(tf, -15.0, 15.0, out=tf)
        return {'q_des': qd, 'kp': kp, 'kd': kd, 'tau_ff': tf}

    return control


def _mod(**kw):
    p = dict(BASE)
    p.update(kw)
    return p


def learn(env, seed):
    rng = np.random.default_rng(seed)
    wall0 = time.time()
    dt = float(getattr(env, 'dt', 0.002))
    presets = [
        _mod(v=0.45, P=0.36),
        _mod(kvx=0.0, kvy=0.0, katt=0.0, kyaw=0.0, ff=0.0, kp=60.0),
        _mod(ff=0.0, kp=100.0, kd=3.0),
        _mod(v=0.8, P=0.34),
        _mod(h=0.25, hsw=0.06),
        _mod(duty=0.6, v=0.5),
        _mod(kvy=0.0, katt=0.0),
        _mod(v=1.0, P=0.32),
        _mod(kp=40.0, kd=1.0, ff=0.9),
        _mod(v=0.5, P=0.30, hsw=0.06, duty=0.5),
    ]
    best_p, best_f, best_x, best_ok = None, -1e9, 0.0, False
    boosted = 0
    sim_used = 0.0
    p = dict(BASE)
    while sim_used < 1800.0 and time.time() - wall0 < 520.0:
        try:
            res = env.episode(make_control(p), T=4.0)
        except Exception:
            break
        tt = np.asarray(res.get('t', []), float).ravel()
        dur = float(tt[-1]) if tt.size else 0.0
        sim_used += max(dur, dt)
        fell = bool(res.get('fell', False))
        xf = float(res.get('x', 0.0))
        nf = float(np.sum(np.asarray(res.get('nonfoot_steps', 0))))
        full = dur >= 4.0 - 0.02
        if (not fell) and full and xf >= 1.0 and nf == 0:
            return make_control(p)
        ok = (not fell) and full
        if ok:
            f = min(xf, 1.5) - (0.5 if nf > 0 else 0.0)
        else:
            f = -2.0 + dur / 4.0 + 0.3 * min(max(xf, 0.0), 1.0)
        if f > best_f:
            best_f, best_p, best_x, best_ok = f, dict(p), xf, (ok and nf == 0)
            boosted = 0
        # next proposal
        if best_ok and best_x < 1.0 and boosted < 2:
            boosted += 1
            p = dict(best_p)
            sc = min(max(1.25 / max(best_x, 0.2), 1.15), 1.8)
            if boosted == 2:
                sc = 0.5 * (sc + 1.0)
                p['P'] = max(p['P'] * 0.9, LO['P'])
            p['v'] = min(p['v'] * sc, HI['v'])
        elif presets:
            p = presets.pop(0)
        else:
            p = dict(best_p)
            for k in p:
                if k in ('t0', 'ramp'):
                    continue
                if p[k] == 0.0 and rng.random() < 0.3:
                    p[k] = BASE[k]
                p[k] = float(min(max(p[k] * np.exp(0.15 * rng.standard_normal()), LO[k]), HI[k]))
    return make_control(best_p if best_p is not None else BASE)
