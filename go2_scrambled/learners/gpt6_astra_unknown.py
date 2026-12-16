import numpy as np

def learn(env, seed):
    """Returns the successful controller, or the best tested controller.
    Uses only the stated interface; no model access or external simulator.
    Simulation budget includes calibration. No performance guarantee.
    """
    rng = np.random.default_rng(seed)
    home = np.asarray(env.home_q, dtype=float).copy()
    limits = np.broadcast_to(np.asarray(env.tau_max, float), (12,)).copy()
    used, calls = 0.0, 0
    best_score, best_control = -np.inf, None

    def get(obj, key):
        return obj[key] if isinstance(obj, dict) else getattr(obj, key)

    def rotation(q, q0):
        q = np.asarray(q, float)
        q = q / max(np.linalg.norm(q), 1e-12)
        w = np.dot(q, q0)
        v = q0[0]*q[1:] - q[0]*q0[1:] - np.cross(q[1:], q0[1:])
        if w < 0:
            w, v = -w, -v
        n = np.linalg.norm(v)
        return v * (2*np.arctan2(n, max(w, 0))/n if n > 1e-9 else 2)

    def skew(v):
        x, y, z = v
        return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])

    class Stop(Exception):
        pass

    class Success(Exception):
        def __init__(self, control):
            self.control = control

    def controller(action, kp, kd, ff):
        # Run policy at 100 Hz; retain the supplied PD law at every physics step.
        kp, kd, ff = kp.copy(), kd.copy(), ff.copy()
        state = {}

        def control(t, s):
            if not state or t < state["last"] - 1e-9:
                state.clear()
                state["p0"] = np.asarray(get(s, "pos"), float).copy()
                q0 = np.asarray(get(s, "quat"), float).copy()
                state["q0"] = q0 / max(np.linalg.norm(q0), 1e-12)
                state["next"] = -1.
                state["last"] = -1.
                state["r"] = np.zeros(3)
                state["omega"] = np.zeros(3)
                control.log = []
            if t + 1e-9 < state["next"]:
                return state["command"]
            q = np.asarray(get(s, "q"), float)
            dq = np.asarray(get(s, "dq"), float)
            pos = np.asarray(get(s, "pos"), float)
            r = rotation(get(s, "quat"), state["q0"])
            if state["last"] >= 0:
                elapsed = max(t - state["last"], .002)
                w = (r - state["r"]) / elapsed
                state["omega"] = .6*state["omega"] + .4*w
            obs = {
                "q": q, "dq": dq, "p": pos - state["p0"],
                "v": np.asarray(get(s, "vel"), float),
                "r": r, "w": state["omega"]
            }
            desired = np.asarray(action(t, obs), float)
            command = {"q_des": desired, "kp": kp, "kd": kd, "tau_ff": ff}
            if control.record:
                tau = np.clip(kp*(desired-q) - kd*dq + ff, -limits, limits)
                control.log.append(np.r_[t, q, pos, r, dq, tau])
            state.update(last=t, next=t+.0099, r=r.copy(), command=command)
            return command

        control.log, control.record = [], True
        return control

    def run(action, kp, kd, ff, T):
        nonlocal used, calls, best_score, best_control
        if used + T > 1799.0 or calls >= 520:
            raise Stop()
        c = controller(action, kp, kd, ff)
        calls += 1
        result = env.episode(c, T)
        n = int(get(result, "steps"))
        used += .002*n
        data = np.asarray(c.log)
        c.record = False
        c.log = []
        fell = bool(get(result, "fell"))
        contacts = int(get(result, "nonfoot_steps"))
        x, y = float(get(result, "x")), float(get(result, "y"))
        if T == 4.0 and n >= 2000 and not fell and contacts == 0 and x >= 1.:
            raise Success(c)
        duration = min(4., .002*n)
        tilt = np.mean(np.sum(data[:, 16:18]**2, axis=1))
        effort = np.mean((data[:, 31:43]/limits)**2)
        score = (x - .65*abs(y) - .18*abs(data[-1, 18])
                 - .12*tilt - .015*effort
                 - float(fell)*(1.0 + 1.2*(1-duration/4))
                 - .35*(contacts > 0) - 2.5*contacts/max(n, 1))
        if T == 4.0 and score > best_score:
            best_score, best_control = score, c
        return result, data, score

    def train():
        nonlocal best_control
        base_kp = np.clip(2.0*limits, 20., 450.)
        standing = []
        zero = np.zeros(12)
        hold = lambda t, s: home
        # Select standing gains before estimating geometry.
        for factor in (1., 2., .6):
            kp = base_kp*factor
            kd = .25*np.sqrt(kp)
            result, data, _ = run(hold, kp, kd, zero, .9)
            height = max(float(data[0, 15]), .18)
            quality = (np.mean(data[-20:, 15])/height
                       - 3*np.mean(np.sum(data[:, 16:18]**2, axis=1))
                       - 3*bool(get(result, "fell"))
                       - bool(get(result, "nonfoot_steps")))
            standing.append((quality, kp, kd, data))
        _, kp, kd, data = max(standing, key=lambda item: item[0])
        ff = np.clip(np.mean(data[-20:, 31:43], axis=0), -.8*limits, .8*limits)
        _, data, _ = run(hold, kp, kd, ff, 1.)
        ff = np.clip(np.mean(data[-25:, 31:43], axis=0), -.8*limits, .8*limits)
        height = max(float(data[0, 15]), .18)
        best_control = controller(hold, kp, kd, ff)
        best_control.record = False

        # With planted feet:
        # dq_leg = A_leg*dpos + D_leg*drotation,
        # D_leg = -A_leg*skew(foot_position).
        # Thus small motions identify signs, groups, and local foot Jacobians.
        XX, YY = [], []
        frequencies = np.array([.43, .79, 1.19, 1.73])
        for trial in range(8):
            mixing = rng.normal(size=(12, 4))
            mixing /= np.maximum(np.linalg.norm(mixing, axis=1, keepdims=True), 1e-9)
            phases = rng.uniform(-np.pi, np.pi, 4)
            amplitude = (.018, .027, .035, .023)[trial % 4]

            def probe(t, s, mixing=mixing, phases=phases, amplitude=amplitude):
                ramp = min(1., t/.3)
                return home + amplitude*ramp*(mixing @ np.sin(
                    2*np.pi*frequencies*t + phases))

            result, data, _ = run(probe, kp, kd, ff, 2.4)
            if bool(get(result, "fell")) or int(get(result, "nonfoot_steps")):
                continue
            keep = ((data[:, 0] > .3)
                    & (np.linalg.norm(data[:, 16:19], axis=1) < .20)
                    & (abs(data[:, 15]-data[0, 15]) < .10*height))
            d = data[keep]
            if len(d) < 35:
                continue
            X = np.c_[d[:, 13:16], height*d[:, 16:19]]
            Y = d[:, 1:13]
            XX.append(X - np.mean(X, axis=0))
            YY.append(Y - np.mean(Y, axis=0))

        B = np.zeros((12, 6))
        reliable = False
        fit_error = np.inf
        if XX:
            X, Y = np.vstack(XX), np.vstack(YY)
            weights = np.ones(len(X))
            for _ in range(4):
                gram = X.T @ (weights[:, None]*X)
                ridge = max(1e-12, 1e-5*np.trace(gram)/6)
                coef = np.linalg.solve(
                    gram + ridge*np.eye(6), X.T @ (weights[:, None]*Y))
                residual = np.linalg.norm(Y-X@coef, axis=1)
                cutoff = max(1e-5, 2.5*np.median(residual))
                weights = np.minimum(1., cutoff/np.maximum(residual, 1e-12))
            B = coef.T
            B[:, 3:] *= height
            sv = np.linalg.svd(X, compute_uv=False)
            fit_error = np.sqrt(np.sum(weights[:, None]*(Y-X@coef)**2)
                                / max(np.sum(weights[:, None]*Y**2), 1e-12))
            reliable = (sv[-1] > .002*sv[0] and fit_error < .45
                        and np.all(np.isfinite(B)))

        # Exhaustive triple fitting plus exact minimum-cost partition:
        # 220 triples, with a small memoized search over joint subsets.
        candidates = {}
        for i in range(10):
            for j in range(i+1, 11):
                for k in range(j+1, 12):
                    ids = np.array([i, j, k])
                    A, D = B[ids, :3], B[ids, 3:]
                    M = np.vstack([-skew(row) for row in A])
                    r = np.linalg.lstsq(M, D.ravel(), rcond=1e-6)[0]
                    denom = np.sum(D*D) + .05*height**2*np.sum(A*A) + 1e-12
                    cost = np.sum((M @ r-D.ravel())**2)/denom
                    cond = min(np.linalg.cond(A), 1e6)
                    cost += .15*((r[2]+height)/height)**2
                    cost += .02*max(0., cond/20.-1.)
                    cost += .1*max(0., abs(r[0])/height-1.8)**2
                    cost += .1*max(0., abs(r[1])/height-1.3)**2
                    mask = (1 << i) | (1 << j) | (1 << k)
                    candidates[mask] = (float(cost), ids, r)
        memo = {0: (0., [])}

        def partition(mask):
            if mask in memo:
                return memo[mask]
            first = (mask & -mask).bit_length()-1
            rest = [j for j in range(first+1, 12) if mask & (1 << j)]
            answer = (np.inf, [])
            for a in range(len(rest)):
                for b in range(a+1, len(rest)):
                    m = (1 << first) | (1 << rest[a]) | (1 << rest[b])
                    tail_cost, tail = partition(mask ^ m)
                    cost = candidates[m][0] + tail_cost
                    if cost < answer[0]:
                        answer = cost, [m] + tail
            memo[mask] = answer
            return answer

        grouping_cost, masks = partition((1 << 12)-1)
        groups = [candidates[m][1] for m in masks]
        feet = np.array([candidates[m][2] for m in masks])
        reliable = (reliable and grouping_cost < 2.5
                    and np.ptp(feet[:, 0]) > .15*height
                    and np.ptp(feet[:, 1]) > .12*height)
        order = np.argsort(-feet[:, 0])
        front = sorted(order[:2], key=lambda i: -feet[i, 1])
        rear = sorted(order[2:], key=lambda i: -feet[i, 1])
        groups = [groups[i] for i in front+rear]
        motor_leg = np.zeros(12, dtype=int)
        for leg, ids in enumerate(groups):
            motor_leg[ids] = leg
        B = np.clip(B, -35., 35.)
        inverse_foot = -B[:, :3]
        frequency0 = np.clip(1.7*np.sqrt(.4/height), 1.2, 2.2)
        phase_sets = np.array([[0., .5, .5, 0.],
                               [0., .5, .75, .25],
                               [0., .5, 0., .5],
                               [0., 0., .5, .5]])
        duties = [.62, .78, .64, .62]
        fore = np.array([1., 1., -1., -1.])

        def make_policy(p, mode):
            if not reliable:
                # No anatomical assumptions in the fallback.
                frequency = frequency0*np.exp(.3*np.clip(p[0], -3, 3))
                bias = .14*np.tanh(p[1:13])
                a = .25*np.tanh(p[13:25])
                b = .25*np.tanh(p[25:37])
                c = .12*np.tanh(p[37:49])
                gain = np.exp(.3*np.clip(p[49], -2, 2))

                def action(t, s):
                    phase = 2*np.pi*frequency*t
                    ramp = min(1., t/.4)
                    return home + ramp*(bias+a*np.sin(phase)
                                        + b*np.cos(phase)+c*np.cos(2*phase))
                return action, kp*gain, kd*np.sqrt(gain)

            frequency = frequency0*np.exp(.3*np.clip(p[0], -3, 3))
            stride = min(.55*height, .34*.62/frequency0*np.exp(
                .35*np.clip(p[1], -3, 3)))
            lift = min(.30*height, .12*height*np.exp(.4*np.clip(p[2], -3, 3)))
            duty = np.clip(duties[mode]+.10*p[3], .48, .87)
            phases = phase_sets[mode].copy()
            phases[2:] += .15*np.tanh(p[4])
            target_pitch = .10*np.tanh(p[5])
            z_bias = height*(-.025+.06*np.tanh(p[6]))
            x_bias = .08*height*np.tanh(p[7])
            gain = np.exp(.35*np.clip(p[8], -2.5, 2.5))
            damping = np.exp(.35*np.clip(p[9], -2.5, 2.5))
            balance = .65*np.exp(.4*np.clip(p[10], -2, 2))
            yaw_gain = .4*np.exp(.4*np.clip(p[11], -2, 2))
            strides = stride*np.exp(.2*np.clip(p[12], -2, 2)*fore)
            lifts = lift*np.exp(.2*np.clip(p[13], -2, 2)*fore)
            scales = np.exp(.18*np.clip(p[14:26], -2, 2))
            bias = .10*np.tanh(p[26:38])

            def action(t, s):
                phase = (frequency*t+phases) % 1.
                stance = phase < duty
                u = np.clip((phase-duty)/(1-duty), 0., 1.)
                smooth = u*u*(3-2*u)
                foot = np.zeros((4, 3))
                foot[:, 0] = x_bias + strides*np.where(
                    stance, .5-phase/duty, -.5+smooth)
                foot[:, 2] = -z_bias + lifts*np.sin(np.pi*u)**2
                delta = np.sum(inverse_foot*foot[motor_leg], axis=1)*scales
                e = np.zeros(6)
                e[1] = np.clip(-.4*s["p"][1]-.08*s["v"][1],
                               -.08*height, .08*height)
                e[2] = np.clip(.4*(z_bias-s["p"][2])-.05*s["v"][2],
                               -.10*height, .10*height)
                e[3:5] = balance*(np.array([0., target_pitch])
                                            - s["r"][:2]-.08*s["w"][:2])
                e[5] = yaw_gain*(-s["r"][2]-.08*s["w"][2])
                e[3:] = np.clip(e[3:], -.22, .22)
                feedback = (B@e)*np.where(stance[motor_leg], 1., .25)
                ramp = min(1., t/.35)
                ramp = ramp*ramp*(3-2*ramp)
                return home + np.clip(ramp*(delta+bias+feedback), -.90, .90)
            return action, kp*gain, kd*damping*np.sqrt(gain)

        def evaluate(p, mode):
            action, pk, dk = make_policy(p, mode)
            return run(action, pk, dk, ff, 4.)[2]

        # Independent gait families; selection subsequently favors the best two.
        total_dim = 38 if reliable else 50
        islands = []
        for mode in range(4 if reliable else 1):
            champion, champion_score = np.zeros(total_dim), -np.inf
            for trial in range(4 if reliable else 12):
                p = np.zeros(total_dim)
                if reliable:
                    if trial == 1:
                        p[1], p[2] = -1., .5
                    elif trial == 2:
                        p[1] = .8
                    elif trial == 3:
                        p[0], p[2] = .7, .7
                else:
                    p[13:49] = rng.normal(0., .65, 36)
                    p[0] = rng.normal(0., .6)
                score = evaluate(p, mode)
                if score > champion_score:
                    champion, champion_score = p.copy(), score
            islands.append(dict(mode=mode, best=champion, score=champion_score))

        def reset_search(st, dimension, sigma):
            st.update(d=dimension, mean=st["best"][:dimension].copy(),
                      C=np.eye(dimension), ps=np.zeros(dimension),
                      pc=np.zeros(dimension), sigma=sigma, age=0, stale=0)

        for st in islands:
            reset_search(st, 14 if reliable else total_dim, .7)

        # Small full-covariance CMA-ES; first tune gait shape, then motor residuals.
        generation = 0
        while True:
            if reliable and generation == 12:
                for st in islands:
                    reset_search(st, total_dim, .5)
            ranking = sorted(range(len(islands)),
                             key=lambda i: islands[i]["score"], reverse=True)
            if generation % 7 == 6:
                which = (generation//7) % len(islands)
            else:
                which = ranking[min(generation % 3 == 1, len(ranking)-1)]
            st = islands[which]
            d, sigma = st["d"], st["sigma"]
            population, mu = 10, 4
            weights = np.log(mu+.5)-np.log(np.arange(1, mu+1))
            weights /= weights.sum()
            mueff = 1./np.sum(weights**2)
            cc = (4+mueff/d)/(d+4+2*mueff/d)
            cs = (mueff+2)/(d+mueff+5)
            c1 = 2/((d+1.3)**2+mueff)
            cmu = min(1-c1, 2*(mueff-2+1/mueff)/((d+2)**2+mueff))
            damp = 1+2*max(0., np.sqrt((mueff-1)/(d+1))-1)+cs
            chi = np.sqrt(d)*(1-1/(4*d)+1/(21*d*d))
            C = .5*(st["C"]+st["C"].T)
            eig, axes = np.linalg.eigh(C)
            eig = np.clip(eig, 1e-5, 1e3)
            root = axes*np.sqrt(eig)
            invroot = (axes/np.sqrt(eig))@axes.T
            noise = rng.normal(size=(population//2, d))
            noise = np.vstack([noise, -noise])
            changes = noise@root.T
            old_mean = st["mean"].copy()
            xs = old_mean+sigma*changes
            scores = []
            improved = False
            for x in xs:
                p = st["best"].copy()
                p[:d] = x
                score = evaluate(p, st["mode"])
                scores.append(score)
                if score > st["score"]:
                    st["best"], st["score"] = p.copy(), score
                    improved = True
            selected = np.argsort(scores)[-mu:][::-1]
            ys = changes[selected]
            step = weights@ys
            st["mean"] = old_mean+sigma*step
            st["age"] += 1
            st["ps"] = ((1-cs)*st["ps"]
                        + np.sqrt(cs*(2-cs)*mueff)*(invroot@step))
            length = np.linalg.norm(st["ps"])
            hsig = (length/np.sqrt(1-(1-cs)**(2*st["age"]))
                    < (1.4+2/(d+1))*chi)
            st["pc"] = ((1-cc)*st["pc"]
                        + hsig*np.sqrt(cc*(2-cc)*mueff)*step)
            st["C"] = ((1-c1-cmu)*C
                       + c1*(np.outer(st["pc"], st["pc"])
                             + (1-hsig)*cc*(2-cc)*C)
                       + cmu*(ys.T*weights)@ys)
            st["sigma"] = np.clip(sigma*np.exp(cs/damp*(length/chi-1)),
                                 .08, 1.7)
            st["stale"] = 0 if improved else st["stale"]+1
            if st["stale"] >= 8:
                reset_search(st, d, .9)
            generation += 1

    try:
        train()
    except Success as success:
        success.control.record = False
        success.control.log = []
        return success.control
    except Stop:
        return best_control
