# python selfcheck.py BODY FIRST LAST   -> one JSON line per wiring FIRST..LAST-1
# GPT-6 Astra's unknown-body learner (../learners/gpt6_astra_unknown.py) fits a linear body model to its own probe data
# and uses that model only if its own reliability test passes; otherwise it falls back to a search over joint-space gait
# numbers. This runs its code, unchanged up to the end of that test, then stops it there and reports:
#   reliable:      whether its own test passed (fit error under 0.45, plus its grouping and foot-spread checks);
#   fit_error:     the fit error its code computed;
#   legs_right:    how many of its four motor groups are one true leg of the hidden wiring;
#   plain_lstsq_unexplained: the unexplained share of a plain least-squares fit (numpy.linalg.lstsq) on the same data.
# Its fit error is computed after line 179 (B[:, 3:] *= height) has also rescaled coef: line 178 (B = coef.T) makes B
# a view of coef, not a copy.
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_any as E

SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learners", "gpt6_astra_unknown.py")).read()
KEY = "        B = np.clip(B, -35., 35.)\n"
assert SRC.count(KEY) == 1
SRC = SRC.replace(KEY, "        raise IDResult(dict(groups=[list(map(int, g)) for g in groups], reliable=bool(reliable), "
                  "fit=float(fit_error), XX=XX, YY=YY))\n" + KEY)


class IDResult(BaseException):
    pass


def check(body, seed):
    env, rec = E.make_env(body, scramble=seed)
    P, S, C = E.wiring(seed)
    np.random.seed(seed)
    random.seed(seed)
    ns = {"IDResult": IDResult, "__name__": "learner"}
    out = None
    try:
        exec(compile(SRC, "gpt6_astra_unknown", "exec"), ns)
        ns["learn"](env, seed)
    except IDResult as e:
        out = e.args[0]
    except E.Done:
        pass
    row = {"body": body, "seed": seed, "probe_s": round(rec["used_s"], 3)}
    if out is None:
        row["id"] = None
        return row
    X, Y = np.vstack(out["XX"]), np.vstack(out["YY"])
    c = np.linalg.lstsq(X, Y, rcond=None)[0]
    row.update({"reliable": out["reliable"], "fit_error": round(out["fit"], 3),
                "legs_right": sum(1 for g in out["groups"] if len({int(P[j] // 3) for j in g}) == 1),
                "plain_lstsq_unexplained": round(float(np.sqrt(((Y - X @ c) ** 2).sum() / (Y ** 2).sum())), 3)})
    return row


if __name__ == "__main__":
    body, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for s in range(a, b):
        print(json.dumps(check(body, s)), flush=True)
