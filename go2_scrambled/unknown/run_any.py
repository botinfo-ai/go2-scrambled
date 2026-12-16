# python run_any.py LEARNER.py SEED --body go2|go1|a1|spot|barkour   (wiring SEED hidden on that body)
# -> one JSON line: seconds of simulated experience to the first success (1800 if none).
#   The learner sees the scrambled joint angles and rates plus the trunk's orientation, angular rate, world position and
#   velocity (env_any.py), as in the scrambled Go2 round.
# The learner may import only numpy and a few standard modules; it has 600 s of wall clock per seed.
import builtins, json, os, random, signal, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_any as env2

ALLOWED = {"numpy", "math", "random", "time", "collections", "itertools", "functools", "heapq", "copy", "dataclasses",
           "typing", "statistics", "bisect", "warnings", "__future__", "abc", "enum", "operator"}
WALL_S = 600


class WallClock(BaseException):
    pass


def main(path, seed, body="go2", sub=1):
    src = open(path).read()
    real_import = builtins.__import__

    def guarded(name, *a, **k):
        if name.split(".")[0] not in ALLOWED and sys._getframe(1).f_globals.get("__name__") == "learner":
            raise ImportError("not allowed in this round: " + name)
        return real_import(name, *a, **k)
    env, rec = env2.make_env(body, scramble=seed, sub=sub)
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
    assert kw.get("body") in env2.BODIES, kw
    main(a[0], int(a[1]), **kw)
