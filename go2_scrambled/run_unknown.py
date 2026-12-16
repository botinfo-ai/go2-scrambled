# python go2_scrambled/run_unknown.py [--all] [--jobs N]
# Unknown bodies: do the learners that walked the scrambled Go2 learn a body, or carry the Go2 in their code? The same
# scrambled wiring (order, direction, zero offset of 12 motors) on four other MuJoCo Menagerie quadrupeds: Unitree Go1,
# Unitree A1, Boston Dynamics Spot and Google Barkour vB (its knee angle has the opposite sign; its knees still point
# backward), plus GPT-6 Astra's own body-model test on those four and the Go2.
#   default: GPT-6 Astra's unknown-body learner on A1, Spot, Barkour vB; its Go2-written scrambled learner on Go1, A1,
#            Barkour vB; its Go2-written IMU-only learner on Go1, A1, Spot (given trunk position and velocity here);
#            its body-model self-check on all five bodies; wirings 0-9.
#   --all:   adds GPT-6 Astra's unknown-body learner on Go1, its Go2-written scrambled learner on Spot, Claude Fable 5.2's
#            unknown-body learner and the no-AI Gaussian-process gait model on all four bodies (about 7 hours: the
#            sum of our per-wiring run times).
# Fetches the five Menagerie models at commit 98a70c5 (each file checked against unknown/menagerie_files.sha256) into
# go2_scrambled/unknown/menagerie_98a70c5/, runs each wiring in its own process (unknown/run_any.py, 600 s of wall clock
# per wiring), compares every row with unknown/results.json and prints one BOTINFO-RESULT line.
# Simulation only: nothing here ran on a real robot.
import hashlib, json, os, platform, statistics, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
UNK = os.path.join(HERE, "unknown")
COMMIT = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
RAW = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/%s/" % COMMIT
MEN = os.path.join(UNK, "menagerie_98a70c5")
BODIES = ("go2", "go1", "a1", "spot", "barkour")
W = list(range(10))

# lane: (who, learner file, bodies in the default run, bodies added by --all)
LANES = {
    "gpt6_astra_unknown": ("GPT-6 Astra, unknown-body learner", "gpt6_astra_unknown.py",
                           ("a1", "spot", "barkour"), ("go1",)),
    "gpt6_astra_scrambled": ("GPT-6 Astra, its Go2-written scrambled learner", "gpt6_astra_scrambled.py",
                             ("go1", "a1", "barkour"), ("spot",)),
    "gpt6_astra_imu_only": ("GPT-6 Astra, its Go2-written IMU-only learner", "gpt6_astra_imu_only.py",
                            ("go1", "a1", "spot"), ()),
    "claude_fable_unknown": ("Claude Fable 5.2, unknown-body learner", "claude_fable_unknown.py",
                             (), ("go1", "a1", "spot", "barkour")),
    "no_ai_gait_model": ("no AI, Gaussian-process gait model", "no_ai_gait_model.py",
                         (), ("go1", "a1", "spot", "barkour")),
}


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fetch():
    for line in open(os.path.join(UNK, "menagerie_files.sha256")):
        want, f = line.split()
        p = os.path.join(MEN, f)
        if os.path.exists(p) and _sha(p) == want:
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        data, total = b"", None
        for k in range(30):                      # a short or cut-off download resumes where it stopped (HTTP Range)
            try:
                req = urllib.request.Request(RAW + f, headers={"Range": "bytes=%d-" % len(data)} if data else {})
                with urllib.request.urlopen(req, timeout=60) as r:
                    if data and r.status != 206:
                        data = b""
                    if not data:
                        total = int(r.headers.get("Content-Length") or 0) or None
                    while True:
                        chunk = r.read(65536)
                        if not chunk:
                            break
                        data += chunk
            except Exception as e:
                print("resume", f, len(data), type(e).__name__, file=sys.stderr)
                time.sleep(min(2 + k, 10))
                continue
            if hashlib.sha256(data).hexdigest() == want:
                open(p, "wb").write(data)
                break
            if total is None or len(data) >= total:
                data, total = b"", None
            time.sleep(0.5)
        else:
            sys.exit("could not fetch %s with the expected sha256" % f)


def job(args):
    env = dict(os.environ, MENAGERIE=MEN)
    out = subprocess.run([sys.executable] + args, cwd=UNK, env=env, capture_output=True, text=True)
    rows = [json.loads(l) for l in out.stdout.splitlines() if l.startswith("{")]
    if not rows:
        sys.stderr.write(out.stderr[-2000:])
    return rows


def same(lane, r, w):
    if w is None:
        return False
    if lane == "selfcheck":
        return all(r.get(k) == w.get(k) for k in ("reliable", "fit_error", "legs_right", "plain_lstsq_unexplained"))
    if w["stop"] == "wall clock":                # our row was cut by the 600 s wall clock: compare only 'did not walk'
        return r["score_s"] == w["score_s"]
    return all(r.get(k) == w.get(k) for k in ("stop", "score_s", "episodes"))


def main():
    a = sys.argv[1:]
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else max(1, min(4, (os.cpu_count() or 2) - 1))
    fetch()
    work = [("selfcheck", b, ["selfcheck.py", b, "0", "10"]) for b in BODIES]
    for lane, (_, f, dflt, extra) in LANES.items():
        for b in dflt + (extra if "--all" in a else ()):
            work += [(lane, b, ["run_any.py", os.path.join("..", "learners", f), str(s), "--body", b]) for s in W]
    want = json.load(open(os.path.join(UNK, "results.json")))["lanes"]
    print("python %s, %s, numpy %s, mujoco %s; %d jobs, %d at a time" % (platform.python_version(), platform.machine(),
          __import__("numpy").__version__, __import__("mujoco").__version__, len(work), jobs), flush=True)
    got = {}
    with ThreadPoolExecutor(jobs) as ex:
        for (lane, b, _), rows in zip(work, ex.map(job, [w[2] for w in work])):
            for r in rows:
                got.setdefault(lane, {}).setdefault(b, {})[str(r["seed"])] = r
    bad, n = [], 0
    for lane in ["selfcheck"] + list(LANES):
        for b in BODIES:
            rs = got.get(lane, {}).get(b, {})
            if not rs:
                continue
            for s, r in rs.items():
                n += 1
                if not same(lane, r, want.get(lane, {}).get(b, {}).get(s)):
                    bad.append((lane, b, s))
            if lane == "selfcheck":
                fe = [r["fit_error"] for r in rs.values()]
                pl = [r["plain_lstsq_unexplained"] for r in rs.values()]
                print("%-22s %-8s its own test passed %d/%d; all 4 leg groups right %d/%d; its fit error %.3f-%.3f (its bar "
                      "0.45); plain least squares on the same data %.3f-%.3f" % (lane, b, sum(r["reliable"] for r in rs.values()),
                      len(rs), sum(r["legs_right"] == 4 for r in rs.values()), len(rs), min(fe), max(fe), min(pl), max(pl)))
            else:
                sc = [r["score_s"] for r in rs.values()]
                print("%-22s %-8s walked 1 m on %d of %d wirings; median %.1f s of simulated experience" % (
                    lane, b, sum(r["stop"] == "success" for r in rs.values()), len(rs), statistics.median(sc)))
    print("BOTINFO-RESULT %s: %d rows from %d jobs compared with unknown/results.json%s" % (
        "MATCH" if not bad and n else "DIFF", n, len(work), "" if not bad else "; differ: %s" % bad[:10]))


if __name__ == "__main__":
    main()
