# The Go2 body for the learning rounds (go2_scrambled/). With neither option it is the plain Menagerie Go2 of the
# learning round on a known body; two options:
#   sub=4: the motor law (PD + clip) is worked out every 0.0005 s; the learner's control is still called every 0.002 s.
#   scramble=k: the learner sees the robot through scrambled wiring drawn from k: a hidden motor order P, a hidden
#     direction S (+1/-1) and a hidden zero offset c (-1..1 rad) per motor. It sees q_obs = S*q[P] + c, dq_obs = S*dq[P],
#     home_q in the same frame; its kp, kd, tau_ff and q_des are read in that frame; tau is computed there and mapped back
#     (tau_true[P] = S*tau_obs), then clipped by each true motor's own limit. Trunk state (quat, gyro, pos, vel) unchanged.
import os
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("GO2_SCENE") or os.path.join(HERE, "unitree_go2_98a70c5", "scene.xml")  # run.py fetches it
BUDGET_S, T_MAX, X_GOAL = 1800.0, 4.0, 1.0
SALT = 20261211


class Done(BaseException):
    pass


def wiring(k):
    r = np.random.default_rng([SALT, int(k)])
    return r.permutation(12), r.choice([-1.0, 1.0], 12), r.uniform(-1.0, 1.0, 12)


def make_env(scramble=None, sub=1):
    m = mujoco.MjModel.from_xml_path(MODEL)
    d = mujoco.MjData(m)
    assert m.nq == 19 and m.nu == 12 and abs(m.opt.timestep - 0.002) < 1e-12
    DT = m.opt.timestep
    m.opt.timestep = DT / sub
    lo, hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
    FLOOR = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    FEET = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("FL", "FR", "RL", "RR")}
    TRUNK = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    if scramble is None:
        P, S, C = np.arange(12), np.ones(12), np.zeros(12)
    else:
        P, S, C = wiring(scramble)
    rec = {"used_s": 0.0, "episodes": 0, "first_success_s": None, "first_success_episode": None, "log": []}

    def episode(control, T=4.0):
        if rec["first_success_s"] is not None or rec["used_s"] >= BUDGET_S - 1e-9:
            raise Done()
        T = float(T)
        if not (0.0 < T <= T_MAX):
            raise ValueError("T must be in (0, 4]")
        T = min(T, BUDGET_S - rec["used_s"])
        mujoco.mj_resetDataKeyframe(m, d, 0)
        N = int(round(T / DT))
        out = {k: [] for k in ("t", "q", "dq", "quat", "gyro", "pos", "vel", "tau")}
        other, fell, steps, err = 0, False, 0, None
        for i in range(N):
            s = {"q": S * d.qpos[7:19][P] + C, "dq": S * d.qvel[6:18][P], "quat": d.qpos[3:7].copy(),
                 "gyro": d.qvel[3:6].copy(), "pos": d.qpos[0:3].copy(), "vel": d.qvel[0:3].copy()}
            try:
                r = control(i * DT, s)
                qd = np.asarray(r["q_des"], float).reshape(12)
                kp = np.broadcast_to(np.asarray(r.get("kp", 40.0), float), (12,))
                kd = np.broadcast_to(np.asarray(r.get("kd", 1.0), float), (12,))
                ff = np.broadcast_to(np.asarray(r.get("tau_ff", 0.0), float), (12,))
                tau_o = kp * (qd - s["q"]) - kd * s["dq"] + ff
                if not np.all(np.isfinite(tau_o)):
                    raise ValueError("non-finite torque")
            except Done:
                raise
            except Exception as e:
                err = "%s at t=%.3f s: %s" % (type(e).__name__, i * DT, str(e)[:120])
                break
            for j in range(sub):
                if j:
                    qo, dqo = S * d.qpos[7:19][P] + C, S * d.qvel[6:18][P]
                    tau_o = kp * (qd - qo) - kd * dqo + ff
                tau = np.empty(12)
                tau[P] = S * tau_o
                tau = np.clip(tau, lo, hi)
                d.ctrl[:] = tau
                mujoco.mj_step(m, d)
            steps += 1
            for k in ("q", "dq", "quat", "gyro", "pos", "vel"):
                out[k].append(s[k])
            out["t"].append(i * DT)
            out["tau"].append(S * tau[P])
            for c in d.contact[:d.ncon]:
                g = {c.geom1, c.geom2}
                if FLOOR in g and not (g - {FLOOR}) <= FEET:
                    other += 1
                    break
            if d.qpos[2] < 0.12 or d.xmat[TRUNK][8] < 0.3:
                fell = True
                break
        used = steps * DT
        rec["used_s"] += used
        rec["episodes"] += 1
        x, y = float(d.qpos[0]), float(d.qpos[1])
        ok = bool(err is None and not fell and other == 0 and steps == int(round(T_MAX / DT)) and x >= X_GOAL)
        res = {k: np.array(v) for k, v in out.items()}
        res.update({"x": x, "y": y, "fell": fell, "error": err, "steps": steps, "nonfoot_steps": other,
                    "seconds": used, "success": ok, "used_total_s": rec["used_s"]})
        rec["log"].append((round(used, 3), round(x, 3), round(y, 3), fell, other, ok))
        if ok:
            rec["first_success_s"] = rec["used_s"]
            rec["first_success_episode"] = rec["episodes"]
            raise Done()
        return res

    class Env:
        pass
    env = Env()
    env.episode = episode
    env.dt = DT
    env.home_q = S * m.key_qpos[0][7:19][P] + C
    env.budget_s = BUDGET_S
    return env, rec
