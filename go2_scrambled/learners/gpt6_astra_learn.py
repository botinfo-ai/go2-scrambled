import numpy as np


def learn(env, seed):
    """Run learning episodes; return a fresh controller for the best parameters."""
    rng = np.random.default_rng(seed)
    dt = float(env.dt)
    home = np.asarray(env.home_q, dtype=float).reshape(12).copy()
    deadline = np.datetime64("now", "s") + np.timedelta64(570, "s")
    spent = 0.0
    records = []
    best_score = -np.inf

    # speed, period, duty, leg depth, clearance, kp, kd,
    # force feedforward, fore-aft foot bias, extra stance width,
    # attitude feedback, velocity-dependent foot placement
    lower = np.array([
        .32, .32, .50, .245, .025, 28., .7,
        0., -.035, 0., .35, 0.
    ])
    upper = np.array([
        .72, .70, .72, .310, .085, 90., 3.5,
        1.30, .045, .040, 1.80, .16
    ])
    initial = np.array([
        .46, .50, .60, .275, .050, 55., 1.4,
        1.00, .008, .015, 1.00, .08
    ])
    span = upper - lower
    best_parameters = initial.copy()

    # Menagerie: thigh/calf length, lateral hip offset, foot-center offset.
    L = .213
    EX = .002
    L2 = np.hypot(L, EX)
    END_ANGLE = np.arctan2(EX, L)
    SIDE = np.array([1., -1., 1., -1.])
    FRONT = np.array([1., 1., -1., -1.])
    D = .0955 * SIDE
    ANCHOR = np.column_stack((
        .1934 * FRONT, .0465 * SIDE, np.zeros(4)
    ))
    PHASE = np.array([0., .5, .5, 0.])  # FL/RR, FR/RL
    MASS = 15.2
    FORCE_MAP = np.tile(np.eye(3), (1, 4))
    REGULARIZER = .03 * np.eye(6)
    QLOW = np.tile([-.65, -.45, -2.65], 4)
    QHIGH = np.tile([.65, 2.60, -.90], 4)

    def field(s, name):
        return s[name] if isinstance(s, dict) else getattr(s, name)

    def smooth(x):
        x = np.clip(x, 0., 1.)
        return x * x * (3. - 2. * x)

    def rotation(quat):
        quat = np.asarray(quat, dtype=float)
        w, x, y, z = quat / max(float(np.linalg.norm(quat)), 1e-12)
        return np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
        ])

    def inverse_kinematics(x, y, z):
        radial = np.sqrt(np.maximum(y*y + z*z - D*D, .01**2))
        hip = np.arctan2(y, -z) - np.arctan2(D, radial)
        cosine = (x*x + radial*radial - L*L - L2*L2) / (2*L*L2)
        knee_effective = -np.arccos(np.clip(cosine, -.995, .995))
        thigh = (
            np.arctan2(-x, radial)
            - np.arctan2(
                L2*np.sin(knee_effective),
                L + L2*np.cos(knee_effective)
            )
        )
        calf = knee_effective - END_ANGLE
        return np.column_stack((hip, thigh, calf)).reshape(12)

    def make_control(parameters):
        (speed, period, duty, depth, clearance, kp, kd,
         feed, x_bias, width, balance, placement) = parameters.copy()

        last_t = None
        previous_target = None
        cached = None
        initial_y = None
        update_interval = max(dt, .004)

        def control(t, s):
            nonlocal last_t, previous_target, cached, initial_y
            t = float(t)

            # Allow the returned controller to be reused after an environment reset.
            if last_t is not None and t < last_t - 1e-9:
                last_t = None
                previous_target = None
                initial_y = None
            if last_t is not None and t - last_t < update_interval - 1e-9:
                return cached

            q = np.asarray(field(s, "q"), dtype=float).reshape(4, 3)
            pos = np.asarray(field(s, "pos"), dtype=float).reshape(3)
            vel = np.asarray(field(s, "vel"), dtype=float).reshape(3)
            gyro = np.asarray(field(s, "gyro"), dtype=float).reshape(3)
            R = rotation(field(s, "quat"))
            if initial_y is None:
                initial_y = float(pos[1])
            lateral_error = pos[1] - initial_y

            roll = np.arctan2(R[2, 1], R[2, 2])
            pitch = np.arcsin(np.clip(-R[2, 0], -1., 1.))
            yaw = np.arctan2(R[1, 0], R[0, 0])

            gait_ramp = float(smooth((t - .15) / .35))
            pose_ramp = float(smooth(t / .25))
            phase = (max(t - .15, 0.) / period + PHASE) % 1.
            stance = phase < duty
            swing_u = np.clip((phase - duty) / (1. - duty), 0., 1.)

            # Stance feet travel backward at the requested forward speed.
            half_stride = .5 * speed * period * duty
            stance_x = half_stride * (1. - 2. * phase / duty)

            # Hermite swing matches the backward stance velocity at both ends.
            u = swing_u
            hermite = 3*u*u - 2*u*u*u
            swing_duration = period * (1. - duty)
            swing_x = (
                half_stride * (2*hermite - 1.)
                - speed * swing_duration * (u - 3*u*u + 2*u*u*u)
            )
            foot_x = gait_ramp * np.where(stance, stance_x, swing_x)
            lift = clearance * np.sin(np.pi*u)**1.5
            foot_z = -depth + gait_ramp * np.where(stance, 0., lift)

            desired_velocity = np.array([
                speed*gait_ramp,
                np.clip(-1.5*lateral_error, -.25, .25),
                0.
            ])
            body_velocity_error = R.T @ (vel - desired_velocity)
            foot_x += x_bias + np.clip(
                placement * body_velocity_error[0], -.045, .045
            )
            foot_y = D + width*SIDE + np.clip(
                1.3*placement * body_velocity_error[1], -.045, .045
            )

            # Shorten the high side and extend the low side to restore attitude.
            foot_z += np.clip(
                balance * (.035*SIDE*roll - .045*FRONT*pitch),
                -.025, .025
            )
            target = inverse_kinematics(foot_x, foot_y, foot_z)
            target = home + pose_ramp * (target - home)
            target = np.clip(target, QLOW, QHIGH)

            # Smooth support transfer; initially all four feet support the body.
            edge = .055
            support = (
                smooth(phase / edge)
                * smooth((duty - phase) / edge)
                * stance
            )
            support = (1. - gait_ramp) + gait_ramp*support

            # Actual foot positions and analytic Jacobian components.
            a, b, c = q.T
            sa, ca = np.sin(a), np.cos(a)
            sb, cb = np.sin(b), np.cos(b)
            su, cu = np.sin(b+c), np.cos(b+c)
            xs = -L*sb - EX*cu - L*su
            zs = -L*cb + EX*su - L*cu
            ys = D*ca - zs*sa
            zz = D*sa + zs*ca
            xc = EX*su - L*cu
            zc = EX*cu + L*su
            feet_body = ANCHOR + np.column_stack((xs, ys, zz))
            feet_world_relative = feet_body @ R.T

            # Desired ground-reaction wrench about the floating-base origin.
            acceleration = np.array([
                3.0*(desired_velocity[0] - vel[0]),
                5.0*(desired_velocity[1] - vel[1]),
                80.0*(depth + .022 - pos[2]) - 8.0*vel[2]
            ])
            acceleration = np.clip(
                acceleration, [-3., -3., -6.], [3., 3., 8.]
            )
            total_force = MASS * (acceleration + [0., 0., 9.81])

            # gyro is interpreted in the body frame, as for a MuJoCo IMU.
            omega_world = R @ gyro
            moment = (
                -balance * np.array([35.*roll, 45.*pitch, 12.*yaw])
                - np.sqrt(balance) * np.array([3., 4., 1.5])*omega_world
            )
            moment = np.clip(moment, [-15., -20., -8.], [15., 20., 8.])

            # Weighted, regularized wrench allocation handles two/four supports.
            A = np.empty((6, 12))
            A[:3] = FORCE_MAP
            for i in range(4):
                rx, ry, rz = feet_world_relative[i]
                A[3:, 3*i:3*i+3] = 4.0 * np.array([
                    [0., -rz, ry],
                    [rz, 0., -rx],
                    [-ry, rx, 0.]
                ])
            weights = np.repeat(support, 3)
            weighted_A = A * weights[None, :]
            wrench = np.concatenate((total_force, 4.0*moment))
            dual = np.linalg.solve(
                weighted_A @ A.T + REGULARIZER, wrench
            )
            forces = (weights * (A.T @ dual)).reshape(4, 3)

            # Unilateral contact and a conservative friction cone.
            forces[:, 2] = np.clip(forces[:, 2], 0., 150.)
            horizontal_norm = np.linalg.norm(forces[:, :2], axis=1)
            friction_scale = np.minimum(
                1., .60*forces[:, 2] / np.maximum(horizontal_norm, 1e-9)
            )
            forces[:, :2] *= friction_scale[:, None]
            forces_body = forces @ R
            fx, fy, fz = forces_body.T

            # Motor torque is -J.T @ ground reaction, not +J.T @ reaction.
            torque = np.column_stack((
                zz*fy - ys*fz,
                -zs*fx - sa*xs*fy + ca*xs*fz,
                -xc*fx + sa*zc*fy - ca*zc*fz
            )).reshape(12)
            torque *= feed

            if previous_target is None:
                target_velocity = np.zeros(12)
            else:
                target_velocity = np.clip(
                    (target - previous_target) / max(t-last_t, dt),
                    -12., 12.
                )

            # Desired-velocity damping plus Menagerie's passive joint damping.
            torque += (kd + 2.0) * target_velocity
            leg_kp = kp * (1. - .25*support)
            cached = {
                "q_des": target.copy(),
                "kp": np.repeat(leg_kp, 3),
                "kd": np.full(12, kd),
                "tau_ff": torque
            }
            previous_target = target.copy()
            last_t = t
            return cached

        return control

    class Finished(Exception):
        pass

    def evaluate(unit_parameters):
        nonlocal spent, best_score, best_parameters

        # Every attempted episode can satisfy the actual four-second criterion.
        if spent + 4.0 > 1800.0 + 1e-9:
            raise Finished
        if np.datetime64("now", "s") >= deadline:
            raise Finished

        unit_parameters = np.clip(unit_parameters, 0., 1.)
        parameters = lower + span*unit_parameters
        result = env.episode(make_control(parameters), T=4.0)
        duration = min(4.0, max(0., float(result["steps"])*dt))
        spent += max(duration, dt)

        fell = bool(result["fell"])
        nonfoot = int(result["nonfoot_steps"])
        full = duration >= 4.0 - .5*dt
        x = float(result["x"])
        y = float(result["y"])

        if full and not fell and nonfoot == 0 and x >= 1.0:
            best_parameters = parameters.copy()
            raise Finished

        quats = np.asarray(result["quat"], dtype=float)
        tilt_rms = 0.
        if quats.size:
            quats = quats.reshape(-1, 4)[::10]
            quats = quats / np.maximum(
                np.linalg.norm(quats, axis=1, keepdims=True), 1e-12
            )
            upright = 1. - 2.*(quats[:, 1]**2 + quats[:, 2]**2)
            tilt_rms = float(np.sqrt(np.mean(
                np.arccos(np.clip(upright, -1., 1.))**2
            )))

        clean_full = full and not fell and nonfoot == 0
        score = (
            4.0*(duration/4.0)
            + 3.0*np.clip(x, -.5, 1.2)
            + 3.0*clean_full
            - 2.0*fell
            - 3.0*(nonfoot > 0)
            - 4.0*min(nonfoot*dt, 1.)
            - .3*abs(y)
            - .4*tilt_rms
        )
        if not np.isfinite(score):
            score = -1e6

        records.append((float(score), unit_parameters.copy()))
        if score > best_score:
            best_score = float(score)
            best_parameters = parameters.copy()
        return float(score)

    try:
        # A few useful controller families before local adaptation.
        priors = [initial.copy()]

        p = initial.copy()
        p[[0, 1, 2, 3, 4, 5, 6, 7]] = [
            .40, .56, .64, .265, .045, 70., 1.8, .85
        ]
        priors.append(p)

        p = initial.copy()
        p[[0, 1, 2, 3, 4, 5, 6]] = [
            .52, .40, .56, .280, .045, 65., 1.2
        ]
        priors.append(p)

        p = initial.copy()
        p[[5, 6, 7]] = [75., 1.5, .35]
        priors.append(p)

        for p in priors:
            evaluate((p-lower)/span)

        # Small-population full-covariance CMA-ES in normalized coordinates.
        n = len(initial)
        population = 8
        mu = population // 2
        weights = np.log(mu + .5) - np.log(np.arange(1, mu+1))
        weights /= weights.sum()
        mueff = 1. / np.sum(weights**2)

        cc = (4. + mueff/n) / (n + 4. + 2.*mueff/n)
        cs = (mueff + 2.) / (n + mueff + 5.)
        c1 = 2. / ((n + 1.3)**2 + mueff)
        cmu = min(
            1.-c1,
            2.*(mueff - 2. + 1./mueff) / ((n+2.)**2 + mueff)
        )
        damping = 1. + 2.*max(
            0., np.sqrt((mueff-1.)/(n+1.))-1.
        ) + cs
        chi = np.sqrt(n) * (1. - 1./(4.*n) + 1./(21.*n*n))
        restart = 0

        while True:
            ranked = sorted(records, key=lambda item: item[0], reverse=True)
            if restart == 0 or rng.random() < .75:
                mean = ranked[0][1].copy()
            else:
                mean = ranked[int(rng.integers(min(6, len(ranked))))][1].copy()

            covariance = np.eye(n)
            path_c = np.zeros(n)
            path_s = np.zeros(n)
            sigma = .18 if restart % 3 != 2 else .32
            stagnant = 0

            for generation in range(24):
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                eigenvalues = np.maximum(eigenvalues, 1e-9)
                root = np.sqrt(eigenvalues)
                inverse_root = (
                    eigenvectors * (1./root)[None, :]
                ) @ eigenvectors.T

                # Antithetic sampling reduces noise in directional comparisons.
                noise = rng.normal(size=(population//2, n))
                noise = np.concatenate((noise, -noise), axis=0)
                directions = (noise*root[None, :]) @ eigenvectors.T
                raw = mean[None, :] + sigma*directions

                # Reflect at bounds instead of accumulating clipped duplicates.
                candidates = 1. - np.abs(1. - np.mod(raw, 2.))
                previous_best = best_score
                scores = np.array([evaluate(u) for u in candidates])
                order = np.argsort(scores)[::-1][:mu]
                selected = candidates[order]
                displacements = (selected - mean[None, :]) / sigma
                mean_step = weights @ displacements
                mean = weights @ selected

                path_s = (
                    (1.-cs)*path_s
                    + np.sqrt(cs*(2.-cs)*mueff)*(inverse_root @ mean_step)
                )
                normalization = np.sqrt(
                    1. - (1.-cs)**(2*(generation+1))
                )
                hsig = float(
                    np.linalg.norm(path_s)/max(normalization, 1e-12)
                    < (1.4 + 2./(n+1.))*chi
                )
                path_c = (
                    (1.-cc)*path_c
                    + hsig*np.sqrt(cc*(2.-cc)*mueff)*mean_step
                )
                rank_mu = (
                    displacements.T * weights[None, :]
                ) @ displacements
                covariance = (
                    (1.-c1-cmu)*covariance
                    + c1*(
                        np.outer(path_c, path_c)
                        + (1.-hsig)*cc*(2.-cc)*covariance
                    )
                    + cmu*rank_mu
                )
                covariance = .5*(covariance + covariance.T)
                sigma *= np.exp(
                    (cs/damping)*(np.linalg.norm(path_s)/chi - 1.)
                )
                sigma = float(np.clip(sigma, .025, .50))

                stagnant = 0 if best_score > previous_best + 1e-4 else stagnant+1
                if stagnant >= 9 or sigma <= .026:
                    break

            restart += 1

    except Finished:
        pass

    return make_control(best_parameters)
