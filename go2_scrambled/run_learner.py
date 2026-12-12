# python go2_scrambled/run_learner.py LEARNER.py SEED [--body scrambled|imu-only|known] [--sub 4]
# -> one JSON line: seconds of simulated experience to the first success (1800 if none).
#   scrambled (default): wiring SEED hidden (motor order, direction, zero offset); trunk pos/vel given (rounds 'scrambled')
#   imu-only: the same wiring, and no world position or velocity reaches the learner (round 'scrambled, IMU only')
#   known: the plain Go2, nothing hidden (the learning round on a known body); SEED only seeds numpy/random
# The learner may import only numpy and a few standard modules; it has 600 s of wall clock per seed.
import builtins, json, os, random, signal, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env2
import env3

ALLOWED = {"numpy", "math", "random", "time", "collections", "itertools", "functools", "heapq", "copy", "dataclasses",
           "typing", "statistics", "bisect", "warnings", "__future__", "abc", "enum", "operator"}
WALL_S = 600


class WallClock(BaseException):
    pass


def main(path, seed, body="scrambled", sub=1):
    src = open(path).read()
    real_import = builtins.__import__

    def guarded(name, *a, **k):
        if name.split(".")[0] not in ALLOWED and sys._getframe(1).f_globals.get("__name__") == "learner":
            raise ImportError("not allowed in this round: " + name)
        return real_import(name, *a, **k)
    if body == "imu-only":
        env, rec = env3.make_env(scramble=seed, sub=sub)
    else:
        env, rec = env2.make_env(scramble=None if body == "known" else seed, sub=sub)
    np.random.seed(seed)
    random.seed(seed)
    ns = {"__name__": "learner"}
    t0, err, stop = time.time(), None, "returned"

    def alarm(*_):
        raise WallClock()
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(WALL_S)
    builtins.__import__ = guarded
    try:
        exec(compile(src, os.path.basename(path), "exec"), ns)
        ns["learn"](env, seed)
    except env2.Done:
        stop = "success" if rec["first_success_s"] is not None else "budget"
    except WallClock:
        stop = "wall clock"
    except Exception as e:
        stop, err = "error", "%s: %s" % (type(e).__name__, str(e)[:200])
    finally:
        builtins.__import__ = real_import
        signal.alarm(0)
    fs = rec["first_success_s"]
    print(json.dumps({"learner": os.path.basename(path), "seed": seed, "body": body, "sub": sub, "stop": stop,
                      "error": err, "first_success_s": None if fs is None else round(fs, 3),
                      "score_s": round(fs, 3) if fs is not None else env2.BUDGET_S,
                      "first_success_episode": rec["first_success_episode"], "episodes": rec["episodes"],
                      "used_s": round(rec["used_s"], 3), "wall_s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {}
    if "--body" in a:
        i = a.index("--body")
        kw["body"] = a[i + 1]
        del a[i:i + 2]
    if "--sub" in a:
        i = a.index("--sub")
        kw["sub"] = int(a[i + 1])
        del a[i:i + 2]
    assert kw.get("body", "scrambled") in ("scrambled", "imu-only", "known"), kw
    main(a[0], int(a[1]), **kw)
