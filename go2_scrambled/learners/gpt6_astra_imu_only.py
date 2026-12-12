import numpy as np


def learn(env, seed):
    rng = np.random.default_rng(seed)
    home = np.asarray(env.home_q, dtype=float).copy()
    nominal = np.tile([0., .9, -1.8], 4)
    deadline = np.datetime64("now", "s") + np.timedelta64(550, "s")
    spent, evaluations = 0., 0
    best_score, best_policy, best_p, best_mapping = -np.inf, None, None, None

    def get(obj, key):
        return obj[key] if isinstance(obj, dict) else getattr(obj, key)

    def rotation(quat):
        a = np.asarray(quat, dtype=float)
        a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
        w, x, y, z = np.moveaxis(a, -1, 0)
        return np.stack([
            1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
            2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
            2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)
        ], axis=-1).reshape(a.shape[:-1] + (3, 3))

    # Gentle, independently excited joints; record observations ourselves.
    # This avoids assuming any particular trajectory-container format.
    records = []
    for trial in range(2):
        frequency = rng.permutation(np.linspace(.7, 3.8, 12))
        phase = rng.uniform(-np.pi, np.pi, 12)
        amplitude = .028 if trial == 0 else .040
        samples = []
        cache = [None, -1.]

        def probe(t, s):
            if cache[0] is None or t >= cache[1] - 1e-9:
                if t > .55:
                    samples.append((np.asarray(get(s, "q")).copy(),
                                    np.asarray(get(s, "quat")).copy()))
                ramp = min(1., t / .35)
                displacement = amplitude * ramp * (
                    .75*np.sin(2*np.pi*frequency*t + phase)
                    + .25*np.sin(2*np.pi*(frequency*.47+.23)*t-phase))
                cache[0] = dict(q_des=home+displacement, kp=45., kd=2.)
                cache[1] = t + .01
            return cache[0]

        result = env.episode(probe, 2.8)
        spent += .002 * int(get(result, "steps"))
        if len(samples) < 8:
            return lambda t, s: dict(q_des=home.copy(), kp=40., kd=2.)
        chosen = np.linspace(0, len(samples)-1, min(44, len(samples))).astype(int)
        records.append((
            np.array([samples[i][0] for i in chosen]),
            rotation(np.array([samples[i][1] for i in chosen]))
        ))

    # Offset bounds restrict joint-type and direction hypotheses.
    # Every hypothesis uses q_true = q_home_true + direction*(q-home).
    options = []
    for origin in [0., .9, -1.8]:
        options.append([(j, d) for j in range(12) for d in [-1., 1.]
                        if abs(home[j]-d*origin) <= 1.000001])
    candidates = []
    for h, dh in options[0]:
        for t, dt in options[1]:
            if h == t:
                continue
            for c, dc in options[2]:
                if c != h and c != t:
                    candidates.append((h, t, c, dh, dt, dc))
    candidates = np.asarray(candidates, dtype=float)
    if len(candidates) == 0:
        return lambda t, s: dict(q_des=home.copy(), kp=40., kd=2.)
    ids = candidates[:, :3].astype(int)
    signs = candidates[:, 3:]
    masks = np.sum(np.left_shift(1, ids), axis=1)
    anchors_x = np.array([.1934, .1934, -.1934, -.1934])
    sides = np.array([1., -1., 1., -1.])
    anchors_y = sides * .0465

    # Candidate foot-center tracks in world axes, without world translation.
    # Correct planted feet all share the same unknown translation track.
    features = []
    for leg in range(4):
        pieces = []
        for Q, R in records:
            angles = (Q[:, ids] - home[ids]) * signs
            a = angles[:, :, 0]
            b = angles[:, :, 1] + .9
            c = angles[:, :, 2] - 1.8
            bc = b+c
            x = -.213*(np.sin(b)+np.sin(bc))-.002*np.cos(bc)
            z0 = -.213*(np.cos(b)+np.cos(bc))+.002*np.sin(bc)
            lateral = sides[leg]*.0955
            foot = np.stack([
                x+anchors_x[leg],
                lateral*np.cos(a)-z0*np.sin(a)+anchors_y[leg],
                lateral*np.sin(a)+z0*np.cos(a)
            ], axis=-1)
            world = np.einsum("tij,tcj->tci", R, foot)
            world -= world.mean(axis=0, keepdims=True)
            pieces.append(world.transpose(1, 0, 2).reshape(len(ids), -1))
        features.append(np.concatenate(pieces, axis=1))

    # Beam search over disjoint triples; begin with diagonally opposite feet.
    order = [0, 3, 1, 2]
    F = [features[j] for j in order]
    norms = [np.sum(f*f, axis=1) for f in F]
    width = 192

    def smallest(matrix, count):
        flat = matrix.ravel()
        n = min(count, int(np.count_nonzero(np.isfinite(flat))))
        if n == 0:
            raise RuntimeError("No consistent motor assignment")
        ix = np.argpartition(flat, n-1)[:n]
        ix = ix[np.argsort(flat[ix])]
        return np.unravel_index(ix, matrix.shape)

    distance = norms[0][:, None] + norms[1][None, :] - 2*(F[0] @ F[1].T)
    distance[(masks[:, None] & masks[None, :]) != 0] = np.inf
    i, j = smallest(distance, width)
    beams = np.column_stack([i, j])
    costs = distance[i, j]
    occupied = masks[i] | masks[j]
    sums = F[0][i] + F[1][j]
    sum_norms = norms[0][i] + norms[1][j]
    del distance
    for k in [2, 3]:
        distance = (costs[:, None] + sum_norms[:, None]
                    + k*norms[k][None, :] - 2*(sums @ F[k].T))
        distance[(occupied[:, None] & masks[None, :]) != 0] = np.inf
        i, j = smallest(distance, width)
        costs = distance[i, j]
        beams = np.column_stack([beams[i], j])
        occupied = occupied[i] | masks[j]
        sums = sums[i] + F[k][j]
        sum_norms = sum_norms[i] + norms[k][j]
        del distance

    mappings = []
    for n in range(min(12, len(beams))):
        if n and costs[n] > max(costs[0], 1e-10)*1.6 + 1e-6:
            break
        index = np.empty((4, 3), dtype=int)
        direction = np.empty((4, 3))
        for k, leg in enumerate(order):
            index[leg] = ids[beams[n, k]]
            direction[leg] = signs[beams[n, k]]
        mapping = (index.ravel().copy(), direction.ravel().copy())
        if not any(np.array_equal(mapping[0], m[0]) and
                   np.array_equal(mapping[1], m[1]) for m in mappings):
            mappings.append(mapping)
        if len(mappings) == 3:
            break
    del features, F, records

    # f, stride, height, clearance, duty, x offset, extra width,
    # kp, kd, gravity feedforward, attitude gain, front/rear height offset.
    lower = np.array([1.5, .065, .235, .035, .50, -.055, 0.,
                      28., .7, 0., 0., -.025])
    upper = np.array([3.5, .225, .315, .105, .70, .055, .05,
                      75., 2.8, 1.15, 1.2, .025])
    start = np.array([2.3, .135, .28, .065, .59, -.008, .015,
                      48., 1.6, .65, .5, 0.])
    span = upper-lower

    def unit(p):
        return np.clip((p-lower)/span, 0., 1.)

    def policy(parameters, mapping):
        f, stride, height, lift, duty, xb, width_, kp, kd, ff, balance, zh = (
            lower + span*np.asarray(parameters))
        index, direction = mapping
        index, direction = index.copy(), direction.copy()
        diagonal = np.array([0., .5, .5, 0.])
        fore = np.array([1., 1., -1., -1.])
        cache = [dict(q_des=home.copy(), kp=float(kp), kd=float(kd)), -1.]
        L1, L2 = .213, np.hypot(.213, .002)
        delta = np.arctan2(.002, .213)

        def control(t, s):
            if t < cache[1] - 1e-9:
                return cache[0]
            cache[1] = t + .01
            quaternion = np.asarray(get(s, "quat"), dtype=float)
            quaternion = quaternion / max(np.linalg.norm(quaternion), 1e-12)
            w, qx, qy, qz = quaternion
            roll = np.arctan2(2*(w*qx+qy*qz), 1-2*(qx*qx+qy*qy))
            pitch = np.arcsin(np.clip(2*(w*qy-qz*qx), -1., 1.))
            yaw = np.arctan2(2*(w*qz+qx*qy), 1-2*(qy*qy+qz*qz))
            gyro = np.asarray(get(s, "gyro"))
            er = np.clip(roll+.12*gyro[0], -.35, .35)
            ep = np.clip(pitch+.12*gyro[1], -.35, .35)
            ey = np.clip(yaw+.10*gyro[2], -.5, .5)

            phase = (f*t+diagonal) % 1.
            stance = phase < duty
            u = np.clip((phase-duty)/(1-duty), 0., 1.)
            swing_x = -.5+u-np.sin(2*np.pi*u)/(2*np.pi)
            x = xb + stride*np.where(stance, .5-phase/duty, swing_x)
            x += .07*ep + sides*.035*ey
            y = sides*(.0955+width_) - .06*er
            z = -height + lift*np.sin(np.pi*u)**2 + fore*zh
            z += balance*(er*sides*.142 - ep*anchors_x)

            # Analytic 3-DOF IK, including the foot sphere's 2 mm x offset.
            sagittal = np.sqrt(np.maximum(y*y+z*z-.0955**2, .02))
            hip = np.arctan2(y, -z)-np.arctan2(sides*.0955, sagittal)
            reach2 = np.clip(x*x+sagittal*sagittal,
                             .14**2, (.98*(L1+L2))**2)
            knee_eff = -np.arccos(np.clip(
                (reach2-L1*L1-L2*L2)/(2*L1*L2), -.98, .98))
            thigh = (np.arctan2(-x, sagittal)
                     - np.arctan2(L2*np.sin(knee_eff),
                                  L1+L2*np.cos(knee_eff)))
            calf = knee_eff-delta
            target = np.column_stack([hip, thigh, calf])
            target[:, 0] = np.clip(target[:, 0], -.65, .65)
            target[:, 1] = np.clip(target[:, 1], -.45, 2.6)
            target[:, 2] = np.clip(target[:, 2], -2.65, -.87)

            blend = np.clip(t/.45, 0., 1.)
            blend = blend*blend*(3-2*blend)
            target = nominal.reshape(4, 3) + blend*(
                target-nominal.reshape(4, 3))
            desired = home.copy()
            desired[index] = home[index] + direction*(target.ravel()-nominal)

            # Downward virtual foot force mapped through J^T.
            # Gains stay unsigned; positions and torques use the hidden signs.
            weights = (1-blend)*np.ones(4) + blend*stance.astype(float)
            fz = ff*150.*weights/max(np.sum(weights), 1.)
            a, b, c = target.T
            bc = b+c
            z0 = -.213*(np.cos(b)+np.cos(bc))+.002*np.sin(bc)
            foot_y = sides*.0955*np.cos(a)-z0*np.sin(a)
            dz_thigh = np.cos(a)*(
                .213*(np.sin(b)+np.sin(bc))+.002*np.cos(bc))
            dz_calf = np.cos(a)*(.213*np.sin(bc)+.002*np.cos(bc))
            torque = -fz[:, None]*np.column_stack(
                [foot_y, dz_thigh, dz_calf])
            feedforward = np.zeros(12)
            feedforward[index] = direction*torque.ravel()*min(1., t/.15)
            cache[0] = dict(q_des=desired, kp=float(kp), kd=float(kd),
                            tau_ff=feedforward)
            return cache[0]

        return control

    def available():
        return (evaluations < 440 and spent+4. <= 1799.
                and np.datetime64("now", "s") < deadline)

    def evaluate(p, mapping):
        nonlocal spent, evaluations, best_score, best_policy, best_p, best_mapping
        controller = policy(p, mapping)
        result = env.episode(controller, 4.)
        steps = int(get(result, "steps"))
        spent += .002*steps
        evaluations += 1
        x, y = float(get(result, "x")), float(get(result, "y"))
        fell = bool(get(result, "fell"))
        nonfoot = int(get(result, "nonfoot_steps"))
        success = steps >= 2000 and x >= 1. and not fell and nonfoot == 0
        score = (x-.4*abs(y)+.15*min(4., .002*steps)
                 -2.5*float(fell)-3.*float(nonfoot > 0)
                 -nonfoot/max(steps, 1))
        if not np.isfinite(score):
            score = -1e6
        if score > best_score or success:
            best_score, best_policy = score, controller
            best_p = np.asarray(p).copy()
            best_mapping = (mapping[0].copy(), mapping[1].copy())
        return score, success, controller

    # Try useful operating points before spending episodes on adaptation.
    starts = [start.copy()]
    for frequency, step, h, gain, gravity in [
        (2.0, .13, .27, 45., .5),
        (2.7, .15, .285, 55., .7),
        (2.3, .18, .28, 55., .8),
        (2.8, .12, .26, 42., .35)
    ]:
        p = start.copy()
        p[[0, 1, 2, 7, 9]] = [frequency, step, h, gain, gravity]
        starts.append(p)

    for p in starts:
        if not available():
            break
        _, success, controller = evaluate(unit(p), mappings[0])
        if success:
            return controller

    # Resolve close calibration hypotheses by their actual locomotion.
    for mapping in mappings[1:]:
        for p in starts[:2]:
            if not available():
                break
            _, success, controller = evaluate(unit(p), mapping)
            if success:
                return controller

    if best_policy is None:
        return policy(unit(start), mappings[0])

    mapping = best_mapping
    center = best_p.copy()
    dimension, population, parents = 12, 12, 6
    weights = np.log(parents+.5)-np.log(np.arange(1, parents+1))
    weights /= weights.sum()
    mu_eff = 1./np.sum(weights*weights)
    cc = (4+mu_eff/dimension)/(dimension+4+2*mu_eff/dimension)
    cs = (mu_eff+2)/(dimension+mu_eff+5)
    c1 = 2/((dimension+1.3)**2+mu_eff)
    cmu = min(1-c1, 2*(mu_eff-2+1/mu_eff) /
              ((dimension+2)**2+mu_eff))
    damping = 1+2*max(0., np.sqrt((mu_eff-1)/(dimension+1))-1)+cs
    chi = np.sqrt(dimension)*(1-1/(4*dimension)+1/(21*dimension**2))
    covariance = np.eye(dimension)
    pc, ps = np.zeros(dimension), np.zeros(dimension)
    sigma, generation, stale = .18, 0, 0

    while available():
        eigenvalues, axes = np.linalg.eigh(
            (covariance+covariance.T)*.5)
        eigenvalues = np.clip(eigenvalues, 1e-5, 100.)
        covariance = (axes*eigenvalues) @ axes.T
        root = (axes*np.sqrt(eigenvalues)) @ axes.T
        inverse_root = (axes/np.sqrt(eigenvalues)) @ axes.T

        # Antithetic proposals reduce noise from limited episode budgets.
        noise = rng.normal(size=(population//2, dimension))
        noise = np.concatenate([noise, -noise], axis=0)
        proposal = center + sigma*(noise @ root.T)
        # Reflect at bounds instead of concentrating samples on boundaries.
        proposal %= 2.
        proposal = np.where(proposal > 1., 2.-proposal, proposal)
        scores, tested = [], []
        previous_best = best_score
        for p in proposal:
            if not available():
                break
            score, success, controller = evaluate(p, mapping)
            if success:
                return controller
            scores.append(score)
            tested.append(p.copy())
        if len(scores) < parents:
            break

        generation += 1
        ranked = np.argsort(scores)[::-1][:parents]
        elite = np.asarray(tested)[ranked]
        previous_center = center.copy()
        center = weights @ elite
        displacement = (center-previous_center)/sigma
        ps = ((1-cs)*ps +
              np.sqrt(cs*(2-cs)*mu_eff)*(inverse_root @ displacement))
        normalized_path = np.linalg.norm(ps) / np.sqrt(
            max(1e-12, 1-(1-cs)**(2*generation)))
        hsig = float(normalized_path < (1.4+2/(dimension+1))*chi)
        pc = ((1-cc)*pc +
              hsig*np.sqrt(cc*(2-cc)*mu_eff)*displacement)
        deviations = (elite-previous_center)/sigma
        covariance = (
            (1-c1-cmu+c1*(1-hsig)*cc*(2-cc))*covariance
            + c1*np.outer(pc, pc)
            + cmu*(deviations.T*weights) @ deviations)
        sigma *= np.exp((cs/damping)*(np.linalg.norm(ps)/chi-1))
        sigma = float(np.clip(sigma, .025, .38))
        stale = stale+1 if best_score <= previous_best+1e-4 else 0

        if stale >= 7:
            center = np.clip(best_p+rng.normal(0., .045, dimension), 0., 1.)
            covariance = np.eye(dimension)
            pc *= 0.
            ps *= 0.
            sigma, generation, stale = .17, 0, 0

    return best_policy
