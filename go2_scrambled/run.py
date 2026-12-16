# go2-scrambled, the Go2 learning rounds: can an AI-written learner learn a body it cannot know in advance?
#   known:     the plain Go2 (MuJoCo Menagerie unitree_go2); write a LEARNER that first walks 1 m.  brief: briefs/brief_learn.txt
#   scrambled: the same Go2 with each motor's order, direction and zero offset hidden (wiring k = seed k). brief: briefs/brief_scrambled.txt
#   imu-only:  the scrambled Go2, and the learner gets no world position or velocity.                brief: briefs/brief_nopos2.txt
# Score per seed: simulated seconds of all episodes up to and including the first success (a full 4 s episode, x >= 1 m,
# no fall, feet only); 1,800 if none. A lane's score is the median over seeds 0-9. Lower wins.
#
#   python go2_scrambled/run.py                # the AI lanes, seeds 0-9
#   python go2_scrambled/run.py --floors       # + the no-AI learners: gait model on all three bodies, random search on known and scrambled
#   python go2_scrambled/run.py --full-budget  # + the known-body learners given 1,800 s on each scrambled wiring
#   python go2_scrambled/run.py --fresh        # + the AI lanes that walked, on fresh wirings 1000-1049
#   --jobs N runs N seeds at once (default 4). --only LANE runs one lane. Run times: go2_scrambled/README.md.
#
# Fetches MuJoCo Menagerie's unitree_go2 (BSD-3-Clause) at commit 98a70c5 on first run (into
# go2_scrambled/unitree_go2_98a70c5/), checks each file's sha256, runs every lane through run_learner.py in its own
# process, compares each seed with results.json and prints one BOTINFO-RESULT line.
# Simulation only: nothing here ran on a real robot.
import hashlib, json, os, platform, shutil, statistics, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
GO2 = HERE                                  # menagerie_files.sha256 and the fetched files live here
COMMIT = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
RAW = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/" + COMMIT + "/unitree_go2/"
FILES = os.path.join(GO2, "unitree_go2_" + COMMIT[:7])
SEEDS, FRESH = list(range(10)), list(range(1000, 1050))

# lane id: (group, who wrote the learner, learner file, body, seeds)
LANES = {
    "known/gpt6_astra": ("ai", "GPT-6 Astra", "gpt6_astra_learn.py", "known", SEEDS),
    "known/claude_fable": ("ai", "Claude Fable 5.2", "claude_fable_learn.py", "known", SEEDS),
    "scrambled/gpt6_astra": ("ai", "GPT-6 Astra", "gpt6_astra_scrambled.py", "scrambled", SEEDS),
    "imu-only/gpt6_astra": ("ai", "GPT-6 Astra", "gpt6_astra_imu_only.py", "imu-only", SEEDS),
    "imu-only/claude_fable": ("ai", "Claude Fable 5.2", "claude_fable_imu_only.py", "imu-only", SEEDS),
    "imu-only/gpt6_astra_scrambled_learner": ("ai", "GPT-6 Astra (its scrambled-round learner)",
                                              "gpt6_astra_scrambled.py", "imu-only", SEEDS),
    "known/no_ai_gait_model": ("floors", "no AI", "no_ai_gait_model.py", "known", SEEDS),
    "known/no_ai_search": ("floors", "no AI", "no_ai_search.py", "known", SEEDS),
    "scrambled/no_ai_gait_model": ("floors", "no AI", "no_ai_gait_model.py", "scrambled", SEEDS),
    "scrambled/no_ai_search": ("floors", "no AI", "no_ai_search.py", "scrambled", SEEDS),
    "imu-only/no_ai_gait_model": ("floors", "no AI", "no_ai_gait_model.py", "imu-only", SEEDS),
    "scrambled/gpt6_astra_learn_learner": ("full-budget", "GPT-6 Astra (its known-body learner)",
                                           "gpt6_astra_learn.py", "scrambled", SEEDS),
    "scrambled/claude_fable_learn_learner": ("full-budget", "Claude Fable 5.2 (its known-body learner)",
                                             "claude_fable_learn.py", "scrambled", SEEDS),
    "fresh/scrambled/gpt6_astra": ("fresh", "GPT-6 Astra", "gpt6_astra_scrambled.py", "scrambled", FRESH),
    "fresh/imu-only/gpt6_astra": ("fresh", "GPT-6 Astra", "gpt6_astra_imu_only.py", "imu-only", FRESH),
    "fresh/imu-only/claude_fable": ("fresh", "Claude Fable 5.2", "claude_fable_imu_only.py", "imu-only", FRESH),
}


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fetch():
    """Menagerie's scene.xml, go2.xml and 16 meshes at the pinned commit, each checked against menagerie_files.sha256."""
    for line in open(os.path.join(GO2, "menagerie_files.sha256")):
        h, f = line.split()
        p = os.path.join(FILES, f)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        for _ in range(4):
            if os.path.exists(p) and _sha(p) == h:
                break
            try:
                with urllib.request.urlopen(RAW + f, timeout=60) as r:
                    open(p, "wb").write(r.read())
            except Exception as e:   # a cut-off download (some proxies) is tried again, with curl when it exists
                print("retrying %s (%s)" % (f, type(e).__name__))
                if shutil.which("curl"):
                    subprocess.call(["curl", "-sSL", "-o", p, RAW + f])
        if not (os.path.exists(p) and _sha(p) == h):
            sys.exit("could not fetch %s with the expected sha256" % f)


def run_one(job):
    lane, seed = job
    _, _, learner, body, _ = LANES[lane]
    out = subprocess.run([sys.executable, os.path.join(HERE, "run_learner.py"), os.path.join(HERE, "learners", learner),
                          str(seed), "--body", body], capture_output=True, text=True,
                         env=dict(os.environ, GO2_SCENE=os.path.join(FILES, "scene.xml")))
    lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
    if not lines:
        return lane, seed, {"stop": "crashed", "score_s": 1800.0, "episodes": None, "error": out.stderr[-300:]}
    return lane, seed, json.loads(lines[-1])


def main():
    a = sys.argv[1:]
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 4
    groups = {"ai"} | {g for g in ("floors", "full-budget", "fresh") if "--" + g in a}
    lanes = [a[a.index("--only") + 1]] if "--only" in a else [k for k, v in LANES.items() if v[0] in groups]
    fetch()
    want = json.load(open(os.path.join(HERE, "results.json")))["lanes"]
    work = [(lane, s) for lane in lanes for s in LANES[lane][4]]
    print("running %d lanes, %d seeds in all, %d at once" % (len(lanes), len(work), jobs), flush=True)
    got = {}
    with ThreadPoolExecutor(jobs) as ex:
        for lane, seed, row in ex.map(run_one, work):
            got.setdefault(lane, {})[seed] = row
    bad = 0
    print("\n%-40s %-9s %10s %13s  %s" % ("lane", "walked 1 m", "median s", "range s", "vs results.json"))
    for lane in lanes:
        rows = got[lane]
        sc = [rows[s]["score_s"] for s in LANES[lane][4]]
        ok = sum(1 for s in LANES[lane][4] if rows[s]["stop"] == "success")
        diff = [s for s in LANES[lane][4] if str(s) not in want.get(lane, {}).get("rows", {})
                or abs(want[lane]["rows"][str(s)]["score_s"] - rows[s]["score_s"]) > 1e-6
                or want[lane]["rows"][str(s)]["episodes"] != rows[s]["episodes"]]
        bad += len(diff)
        print("%-40s %4d of %-3d %10.2f %13s  %s" % (lane, ok, len(sc), statistics.median(sc),
                                                    "%.2f-%.2f" % (min(sc), max(sc)),
                                                    "MATCH" if not diff else "DIFF on seeds %s" % diff[:10]))
    json.dump({"lanes": {k: {"rows": {str(s): r for s, r in v.items()}} for k, v in got.items()},
               "python": platform.python_version()}, open(os.path.join(HERE, "my_results.json"), "w"), indent=1)
    import mujoco, numpy
    print("\nmujoco %s, numpy %s, python %s; your rows: go2_scrambled/my_results.json" % (
        mujoco.__version__, numpy.__version__, platform.python_version()))
    print("BOTINFO-RESULT %s (%d lanes, %d seeds; %d differ from results.json)" % (
        "MATCH" if not bad else "DIFF", len(lanes), len(work), bad))


if __name__ == "__main__":
    main()
