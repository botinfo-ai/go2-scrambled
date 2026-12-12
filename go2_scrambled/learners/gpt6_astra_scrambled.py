import numpy as np


def learn(env, seed):
    """Run identification and gait search; return the first successful controller,
    or the best controller found. Uses only the stated public environment API.
    """
    rng = np.random.default_rng(seed)
    home = np.asarray(env.home_q, dtype=float).copy()
    dt = 0.002
    deadline = np.datetime64("now", "s") + np.timedelta64(570, "s")
    used = 0.0

    side = np.array([1., -1., 1., -1.])
    roots = np.array([
        [.1934, .0465, 0.], [.1934, -.0465, 0.],
        [-.1934, .0465, 0.], [-.1934, -.0465, 0.]
    ])
    q0 = np.tile([0., .9, -1.8], (4, 1))
    L, A, toe = .213, .0955, .002
    L2 = np.hypot(L, toe)
    toe_angle = np.arctan2(toe, L)

    def get(obj, name, default=None):
        return obj.get(name, default) if isinstance(obj, dict) else getattr(
            obj, name, default
        )

    def rotation(quat):
        q = np.asarray(quat, dtype=float)
        w, x, y, z = q / max(np.linalg.norm(q), 1e-12)
        return np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
        ])

    def exhausted(T=4.0):
        return used + T > 1795.0 or np.datetime64("now", "s") >= deadline

    def run(control, T):
        nonlocal used
        result = env.episode(control, T=T)
        used += dt * int(get(result, "steps"))
        return result

    def smooth(x):
        x = np.clip(x, 0., 1.)
        return x*x*(3. - 2.*x)

    def fk(q):
        """Foot centers and translational Jacobians in trunk coordinates."""
        h, b, c = q.T
        sh, ch = np.sin(h), np.cos(h)
        x2 = -L*np.sin(b+c) - toe*np.cos(b+c)
        z2 = -L*np.cos(b+c) + toe*np.sin(b+c)
        x = -L*np.sin(b) + x2
        z = -L*np.cos(b) + z2
        yrot = side*A*ch - z*sh
        zrot = side*A*sh + z*ch
        feet = roots + np.column_stack((x, yrot, zrot))
        J = np.zeros((4, 3, 3))
        J[:, :, 0] = np.column_stack((np.zeros(4), -zrot, yrot))
        J[:, :, 1] = np.column_stack((z, x*sh, -x*ch))
        J[:, :, 2] = np.column_stack((z2, x2*sh, -x2*ch))
        return feet, J

    def ik(x, y, z):
        """Positions relative to each abduction joint, including hip offset."""
        vertical = np.sqrt(np.maximum(y*y + z*z - A*A, .0025))
        h = np.arctan2(y, -z) - np.arctan2(side*A, vertical)
        cosine = (x*x + vertical*vertical - L*L - L2*L2)/(2*L*L2)
        knee = -np.arccos(np.clip(cosine, -.985, .985))
        b = np.arctan2(-x, vertical) - np.arctan2(
            L2*np.sin(knee), L + L2*np.cos(knee)
        )
        return np.clip(
            np.column_stack((h, b, knee-toe_angle)),
            [-.65, -.25, -2.65], [.65, 2.5, -.86]
        )

    # Identification: all observations come from control callbacks, so no
    # particular layout for the returned per-step trace is assumed.
    recordings = []

    def probe(T, amplitude):
        freq = rng.uniform(.65, 1.9, 12)
        phase = rng.uniform(-np.pi, np.pi, 12)
        rows = []
        last_sample = -1.

        def control(t, s):
            nonlocal last_sample
            if t >= .45 and t - last_sample >= .019:
                R = rotation(get(s, "quat"))
                pos = np.asarray(get(s, "pos"), dtype=float)
                if R[2, 2] > .93 and pos[2] > .20:
                    rows.append((
                        np.asarray(get(s, "q"), dtype=float).copy(),
                        pos.copy(), R
                    ))
                last_sample = t
            u = max(0., t-.40)
            excitation = amplitude*smooth(u/.25)*np.sin(
                2*np.pi*freq*u + phase
            )
            return {"q_des": home+excitation, "kp": 70., "kd": 2.2}

        run(control, T)
        if len(rows) >= 8:
            recordings.append(rows)

    # A candidate direction is legal only if its implied offset is in [-1, 1].
    options = []
    for nominal in (0., .9, -1.8):
        options.append([
            (i, d) for i in range(12) for d in (-1., 1.)
            if abs(home[i] - d*nominal) <= 1.000001
        ])
    triples, directions, masks = [], [], []
    for i, di in options[0]:
        for j, dj in options[1]:
            if i == j:
                continue
            for k, dk in options[2]:
                if k == i or k == j:
                    continue
                triples.append((i, j, k))
                directions.append((di, dj, dk))
                masks.append((1 << i) | (1 << j) | (1 << k))
    triples = np.asarray(triples, dtype=int)
    directions = np.asarray(directions)
    masks = np.asarray(masks, dtype=int)

    def identify():
        rows = [row for recording in recordings for row in recording]
        Q = np.asarray([r[0] for r in rows])
        P = np.asarray([r[1] for r in rows])
        R = np.asarray([r[2] for r in rows])
        bounds = np.cumsum([0] + [len(r) for r in recordings])

        angles = []
        for axis, nominal in enumerate((0., .9, -1.8)):
            indices = triples[:, axis]
            angles.append(
                nominal + directions[:, axis, None] *
                (Q[:, indices].T - home[indices, None])
            )
        h, b, c = angles
        sh, ch = np.sin(h), np.cos(h)
        x = -L*np.sin(b) - L*np.sin(b+c) - toe*np.cos(b+c)
        z = -L*np.cos(b) - L*np.cos(b+c) + toe*np.sin(b+c)

        choices = []
        for leg in range(4):
            bx = roots[leg, 0] + x
            by = roots[leg, 1] + side[leg]*A*ch - z*sh
            bz = side[leg]*A*sh + z*ch
            world = (
                P[None, :, :]
                + bx[:, :, None]*R[None, :, :, 0]
                + by[:, :, None]*R[None, :, :, 1]
                + bz[:, :, None]*R[None, :, :, 2]
            )

            cost = np.zeros(len(triples))
            for a, e in zip(bounds[:-1], bounds[1:]):
                points = world[:, a:e]
                center = np.median(points, axis=1, keepdims=True)
                errors = np.sum((points-center)**2, axis=2)
                keep = max(2, int(.8*(e-a)))
                # Trim occasional unloading/slip, without requiring contacts.
                residual = np.mean(
                    np.partition(errors, keep-1, axis=1)[:, :keep], axis=1
                )
                ground = .03*(center[:, 0, 2]-.022)**2
                cost += (e-a)/len(rows)*(residual+ground)

            # Two candidates per motor subset preserve the two best global
            # assignments, including direction/role ambiguities.
            counts, candidates = {}, []
            for ci in np.argsort(cost):
                mask = int(masks[ci])
                count = counts.get(mask, 0)
                if count < 2:
                    candidates.append((mask, int(ci), float(cost[ci])))
                    counts[mask] = count+1
            choices.append(candidates)

        # Exact disjoint assignment across the four legs; no SciPy required.
        states = {0: [(0., ())]}
        for candidates in choices:
            nxt = {}
            for occupied, paths in states.items():
                for mask, ci, value in candidates:
                    if occupied & mask:
                        continue
                    key = occupied | mask
                    for score, path in paths:
                        candidate = (score+value, path+(ci,))
                        entries = nxt.get(key)
                        if entries is None:
                            nxt[key] = [candidate]
                        elif candidate[0] < entries[0][0]:
                            entries.insert(0, candidate)
                            del entries[2:]
                        elif len(entries) == 1:
                            entries.append(candidate)
                        elif candidate[0] < entries[1][0]:
                            entries[1] = candidate
            states = nxt

        answers = []
        for cost, path in states[(1 << 12)-1]:
            path = np.asarray(path)
            answers.append((
                cost, triples[path].ravel(), directions[path].ravel()
            ))
        return answers

    mappings = None
    for T, amplitude in ((2.1, .045), (1.6, .035), (1.8, .055)):
        if exhausted(T):
            break
        probe(T, amplitude)
        if not recordings:
            continue
        mappings = identify()
        good_fit = np.sqrt(mappings[0][0]/4.) < .003
        separated = (
            len(mappings) == 1
            or mappings[1][0]-mappings[0][0]
            > max(2e-7, .15*mappings[0][0])
        )
        if good_fit and separated:
            break

    if mappings is None:
        # There was insufficient usable standing data.
        return lambda t, s: {"q_des": home.copy(), "kp": 60., "kd": 2.}

    def make_policy(parameters, mapping):
        p = np.asarray(parameters, dtype=float).copy()
        _, order, direction = mapping
        order, direction = order.copy(), direction.copy()
        last_t = -np.inf
        previous_R = None
        omega = np.zeros(3)
        cached = None

        def control(t, s):
            nonlocal last_t, previous_R, omega, cached
            if t < last_t or t <= 1e-12:
                last_t = -np.inf
                previous_R = None
                omega = np.zeros(3)
                cached = None
            if cached is not None and t-last_t < .0079:
                return cached

            observed = np.asarray(get(s, "q"), dtype=float)
            q = q0 + (
                direction*(observed[order]-home[order])
            ).reshape(4, 3)
            R = rotation(get(s, "quat"))
            pos = np.asarray(get(s, "pos"), dtype=float)
            vel = np.asarray(get(s, "vel"), dtype=float)

            # Derive world angular velocity from quaternions, avoiding an
            # assumption about the frame of the supplied gyro.
            if previous_R is not None:
                relative = R @ previous_R.T
                delta = max(t-last_t, dt)
                measured = np.array([
                    relative[2, 1]-relative[1, 2],
                    relative[0, 2]-relative[2, 0],
                    relative[1, 0]-relative[0, 1]
                ])/(2*delta)
                omega = .35*omega + .65*measured
            previous_R = R
            last_t = t

            speed, period, duty, height, lift = p[:5]
            xbias, width, stiffness, attitude_gain, velocity_gain = p[5:]
            ramp = smooth((t-.35)/.55)
            desired_speed = speed*ramp
            phase = (
                max(0., t-.35)/period + np.array([0., .5, .5, 0.])
            ) % 1.
            stance = phase < duty
            swing_u = np.clip((phase-duty)/(1.-duty), 0., 1.)
            stride = speed*period*duty

            sweep = np.where(
                stance,
                stride*(.5-phase/duty),
                stride*(-.5+smooth(swing_u))
            )
            rise = np.where(stance, 0., lift*np.sin(np.pi*swing_u)**2)
            body_velocity = R.T @ vel
            foot_x = (
                ramp*xbias + ramp*sweep
                + np.clip(.08*(body_velocity[0]-desired_speed), -.04, .04)
            )
            foot_y = (
                side*(A+width)
                + np.clip(.04*body_velocity[1]+.02*pos[1], -.025, .025)
            )
            foot_z = np.full(4, .022-height) + ramp*rise
            target = ik(foot_x, foot_y, foot_z)
            target = q0 + smooth(t/.30)*(target-q0)

            # Smooth loading around touchdown/toe-off.
            loading = np.where(
                stance,
                np.clip(np.minimum(phase, duty-phase)/.045, .04, 1.),
                0.
            )
            loading = (1.-ramp) + ramp*loading
            feet, J = fk(q)

            acceleration = np.array([
                velocity_gain*(desired_speed-vel[0]),
                -velocity_gain*vel[1]-2.*pos[1],
                30.*(height-pos[2])-5.*vel[2]
            ])
            acceleration = np.clip(acceleration, [-3., -3., -5.],
                                   [3., 3., 5.])
            force = 15.2*(acceleration + np.array([0., 0., 9.81]))
            orientation_error = .5*np.sum(
                np.cross(R.T, np.eye(3)), axis=0
            )
            moment = (
                attitude_gain*np.array([1., 1., .45])*orientation_error
                - np.array([2., 2., 1.])*omega
            )
            moment = np.clip(moment, [-18., -18., -8.], [18., 18., 8.])
            wrench = np.r_[force, moment]

            # Regularized least-norm contact forces. The small moment
            # regularizer also handles the rank deficiency of two feet.
            H = np.zeros((6, 12))
            lever = (feet-np.array([0., 0., -.02])) @ R.T
            for leg in range(4):
                x, y, z = lever[leg]
                H[:3, 3*leg:3*leg+3] = np.eye(3)
                H[3:, 3*leg:3*leg+3] = np.array([
                    [0., -z, y], [z, 0., -x], [-y, x, 0.]
                ])
            weights = np.repeat(loading, 3)
            normal = (H*weights[None, :]) @ H.T
            normal += np.diag([.01, .01, .01, .002, .002, .002])
            forces = (
                weights*(H.T @ np.linalg.solve(normal, wrench))
            ).reshape(4, 3)
            forces[:, 2] = np.clip(forces[:, 2], 0., 130.)
            horizontal = np.linalg.norm(forces[:, :2], axis=1)
            forces[:, :2] *= np.minimum(
                1., .65*forces[:, 2]/np.maximum(horizontal, 1e-9)
            )[:, None]
            forces *= smooth(t/.15)

            # Ground reaction is opposite to the actuator's force on a foot.
            force_body = forces @ R
            torque = -np.einsum("lij,li->lj", J, force_body)
            torque = np.clip(
                torque, -.8*np.array([23.7, 23.7, 45.43]),
                .8*np.array([23.7, 23.7, 45.43])
            )

            command = home.copy()
            command[order] = home[order] + direction*(target-q0).ravel()
            ff = np.zeros(12)
            ff[order] = direction*torque.ravel()
            kp = np.empty(12)
            kd = np.empty(12)
            kp[order] = np.tile([.8*stiffness, stiffness, stiffness], 4)
            kd[order] = np.tile([1.5, 1.8, 1.8], 4)
            cached = {"q_des": command, "kp": kp, "kd": kd, "tau_ff": ff}
            return cached

        return control

    # Physical parameter bounds; search operates in normalized coordinates.
    lower = np.array([.28, .34, .52, .255, .025, -.055, -.015, 32., 12., 1.5])
    upper = np.array([.70, .78, .77, .330, .095,  .055,  .035, 85., 65., 7.0])
    starts = [
        np.array([.42, .50, .62, .285, .055, 0.,   .005, 55., 30., 4.]),
        np.array([.40, .55, .68, .280, .055, 0.,   .010, 50., 35., 3.]),
        np.array([.48, .42, .57, .290, .065, -.01, .010, 65., 30., 4.]),
        np.array([.36, .68, .75, .275, .045, .015, .015, 55., 40., 3.])
    ]

    def normalize(p):
        return (p-lower)/(upper-lower)

    def evaluate(p, mapping):
        if exhausted():
            return None
        result = run(make_policy(p, mapping), 4.)
        steps = int(get(result, "steps"))
        nonfoot = int(get(result, "nonfoot_steps"))
        fell = bool(get(result, "fell"))
        x, y = float(get(result, "x")), float(get(result, "y"))
        full = steps >= 2000
        success = full and not fell and nonfoot == 0 and x >= 1.
        if full and not fell and nonfoot == 0:
            score = 5. + x - .20*abs(y)
        else:
            duration = min(4., steps*dt)
            score = min(
                4.,
                x - .25*abs(y) - (4.-duration)
                - 3.*fell - 4.*(nonfoot > 0)
                - 8.*nonfoot/max(steps, 1)
            )
        if not np.isfinite(score):
            score = -1e6
        return score, success

    best_score = -np.inf
    best_p = starts[0].copy()
    best_mapping = mappings[0]

    for mi, mapping in enumerate(mappings):
        if mi:
            # Only spend gait trials on a genuinely ambiguous assignment.
            if mapping[0]-mappings[0][0] > max(1e-6, .5*mappings[0][0]):
                break
        for p in (starts if mi == 0 else starts[:2]):
            outcome = evaluate(p, mapping)
            if outcome is None:
                return make_policy(best_p, best_mapping)
            score, success = outcome
            if success:
                return make_policy(p, mapping)
            if score > best_score:
                best_score, best_p, best_mapping = score, p.copy(), mapping

    mapping = best_mapping
    mean = normalize(best_p)
    deviation = np.full(len(mean), .14)

    # Elitist cross-entropy search with paired perturbations and periodic
    # widening. All trials retain the full four-second success opportunity.
    for generation in range(1000):
        if exhausted():
            break
        if generation and generation % 10 == 0:
            mean = normalize(best_p)
            deviation = np.maximum(deviation, .13)
        if generation and generation % 30 == 0:
            mean = .7*normalize(best_p) + .3*rng.random(len(mean))

        noise = rng.normal(size=(4, len(mean)))
        population = np.clip(
            mean + np.concatenate((noise, -noise), axis=0)*deviation,
            0., 1.
        )
        evaluated = [(best_score, normalize(best_p))]
        for z in population:
            p = lower + z*(upper-lower)
            outcome = evaluate(p, mapping)
            if outcome is None:
                return make_policy(best_p, best_mapping)
            score, success = outcome
            if success:
                return make_policy(p, mapping)
            evaluated.append((score, z.copy()))
            if score > best_score:
                best_score, best_p, best_mapping = score, p.copy(), mapping

        evaluated.sort(key=lambda item: item[0], reverse=True)
        elite = np.asarray([item[1] for item in evaluated[:4]])
        weights = np.array([.4, .3, .2, .1])
        center = np.sum(elite*weights[:, None], axis=0)
        spread = np.sqrt(np.sum(
            weights[:, None]*(elite-center)**2, axis=0
        ))
        mean = .35*mean + .65*center
        deviation = np.clip(
            .6*deviation + .4*np.maximum(spread, .035), .035, .30
        )

    return make_policy(best_p, best_mapping)
