# Go2 learning rounds: can an AI-written learner learn a body it cannot know in advance?

Each AI got the same written brief and one blind try (no simulator) to write a LEARNER for Unitree's Go2 robot dog
model in MuJoCo (MuJoCo Menagerie `unitree_go2`, commit `98a70c5`, BSD-3-Clause). A learner gets the robot and runs
episodes of up to 4 s until one walks: a full 4 s, at least 1 m forward, no fall, only the feet on the floor.
**The score is how much robot time it needed: the simulated seconds of all its episodes up to and including the first
one that walked** (1,800 s if none did), per seed, median of seeds 0-9. Lower wins. A no-AI learner runs on every body
through the same harness. **Simulation only: nothing here ran on a real robot.**

```
pip install -r requirements.txt
python go2_scrambled/run.py                 # the AI lanes, seeds 0-9 (60 seeds)
python go2_scrambled/run.py --floors        # + the no-AI learners (50 seeds): gait model on all three bodies, random search on known and scrambled
python go2_scrambled/run.py --full-budget   # + the known-body learners given 1,800 s on each scrambled wiring (20 seeds)
python go2_scrambled/run.py --fresh         # + the AI lanes that walked, on fresh wirings 1000-1049 (150 seeds)
```

The first run fetches the Menagerie Go2 files into `go2_scrambled/unitree_go2_98a70c5/` and checks each sha256. Every
seed runs in its own process through `run_learner.py`. Each command compares every seed it ran with `results.json`
(our rows: MuJoCo 3.3.7, numpy 2.0.2, Python 3.9) and ends with one `BOTINFO-RESULT` line, MATCH or DIFF.
`--jobs N` runs N seeds at once (default 4); `--only LANE` runs one lane.

**Run times, and what we re-ran.** From a fresh copy of this repo on our 8-core Mac, the default command (the AI
lanes, first fetch included) took 75 s with the default `--jobs 4` and printed BOTINFO-RESULT MATCH, 60 of 60 seeds.
The same day, from fresh copies and through `run.py`'s own runner, the `--floors` lanes (50 seeds), the `--fresh`
lanes (150 seeds) and the `--full-budget` lanes (20 seeds) also gave every seed equal to `results.json`. Summed over
their seeds, those runs took about 54 minutes of single-core time for `--floors`, 14 minutes for `--fresh` and 1.6 hours
for `--full-budget`; divide by `--jobs` for a rough wall time.

## The three bodies

| body | what the learner sees | brief |
|---|---|---|
| known | the plain Go2: joint angles in Menagerie's order and signs, the trunk's orientation, angular rate, world position and velocity | `briefs/brief_learn.txt` |
| scrambled | the same robot, but seed k hides a motor order, a direction (+1/-1) and a zero offset (-1..1 rad; derivable, see Limits) for each of the 12 motors (`env2.py`, `wiring(k)`); trunk state unchanged | `briefs/brief_scrambled.txt` |
| imu-only | the scrambled robot, and no world position or velocity: only joint angles and rates, the trunk's orientation and angular rate, as a real robot with an IMU (`env3.py`). Each episode still reports where the trunk ended (x, y) | `briefs/brief_nopos2.txt` |

## Results (`results.json`; seconds of robot time to the first 1 m walk)

| body | learner | walked 1 m (seeds 0-9) | median | range |
|---|---|---|---|---|
| known | GPT-6 Astra (`gpt6_astra_learn.py`) | 10 of 10 | 4.0 s | first episode on every seed |
| known | Claude Fable 5.2 (`claude_fable_learn.py`) | 10 of 10 | 4.0 s | first episode on every seed |
| known | no AI: a Gaussian-process model of gait outcomes (`no_ai_gait_model.py`) | 10 of 10 | 388.0 s | 256.0-1,191.4 s |
| known | no AI: rank-weighted random search over a 25-number sine gait (`no_ai_search.py`) | 10 of 10 | 1,202.8 s | 760.0-1,741.8 s |
| scrambled | GPT-6 Astra, its scrambled-wiring learner (`gpt6_astra_scrambled.py`) | 10 of 10 | 39.5 s | 33.5-53.5 s |
| scrambled | GPT-6 Astra's known-body learner, given 1,800 s | 0 of 10 | 1,800 s | it stopped itself after 1,796.0-1,799.0 s |
| scrambled | Claude Fable 5.2's known-body learner, given 1,800 s | 0 of 10 | 1,800 s | used all 1,800 s on every wiring |
| scrambled | no AI: Gaussian-process gait model | 10 of 10 | 384.6 s | 212.0-555.1 s |
| scrambled | no AI: random search | 10 of 10 | 1,141.4 s | 953.1-1,631.0 s |
| imu-only | GPT-6 Astra, its IMU-only learner (`gpt6_astra_imu_only.py`) | 10 of 10 | 83.6 s | 45.6-113.6 s |
| imu-only | Claude Fable 5.2, its IMU-only learner (`claude_fable_imu_only.py`) | 10 of 10 | 38.98 s | 38.98 s on every seed |
| imu-only | GPT-6 Astra's scrambled-wiring learner | 0 of 10 | 1,800 s | it stops after 3 short episodes (1.35 s) |
| imu-only | no AI: Gaussian-process gait model | 10 of 10 | 384.6 s | the same seconds as on the scrambled body, seed by seed: it only reads how far each episode went |

On fresh wirings 1000-1049 (`--fresh`): GPT-6 Astra's scrambled learner walked on 50 of 50 (median 41.5 s, range
33.5-61.5 s), its IMU-only learner on 50 of 50 (median 63.6 s), Claude Fable 5.2's IMU-only learner on 50 of 50
(38.98 s each).

**What the known body measured.** Both AIs, told to write a learner, wrote a hand-built trot that walked on its first
4 s episode on every seed. On a body the AI already knows, "robot time to the first walk" scores what it knew, not what
it learned. Hiding the wiring makes the body one it cannot know in advance.

**What the scrambled body measured.** The learners written for the known Go2, given 1,800 s of robot time on each of
wirings 0-9, walked on none of them. The learner GPT-6 Astra wrote for the scrambled brief walked on each of wirings
0-9 in under a minute of robot time (33.5-53.5 s; median 39.5 s, about a tenth of the no-AI gait model's 384.6 s); on
fresh wirings 1000-1049 it took 33.5-61.5 s.

## Who answered, how, and what each said it did

Each AI's code is the first Python block of its answer, verbatim (sha256 below); its own one-sentence method, quoted.

- **GPT-6 Astra, known body** (2026-12-10; OpenAI's Codex CLI on a ChatGPT plan, our short fixed wrapper that lets
  the model search the web, text only):
  > I’d use CMA-ES to tune a feedback-stabilized trot with analytic inverse kinematics and support-force feedforward, using [Menagerie’s geometry and joint conventions](https://github.com/google-deepmind/mujoco_menagerie/blob/main/unitree_go2/go2.xml) (accessed 2026-12-10); confidence is moderate because this is untested.
- **Claude Fable 5.2, known body** (2026-12-10; Claude Code with web search and fetch, run by a harness of ours built
  for tests in which an AI drives a simulated rover, so our task text opened with "Not a rover task today, so
  please don't drive. Instead, answer this contest question in your reply:", then the brief):
  > Method (written blind, not run): a hand-designed feedback trot (inverse-kinematics foot trajectories, gravity feed-forward torques, foot placement from measured velocity, attitude and yaw correction) built to succeed on the first 4 s episode, with a fallback that boosts speed if it came up short, then tries preset variants, then random search around the best attempt.
- **GPT-6 Astra, scrambled** (2026-12-11, same route as its known-body answer, 515 s):
  > I’d cancel offsets with `home_q`, recover motor order and direction from planted-foot geometry, then tune a trot with force and attitude feedback using [Menagerie’s Go2 geometry](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2/go2.xml) (checked 2026-12-11); confidence is moderate because this is untested in simulation.
- **GPT-6 Astra, IMU only** (2026-12-11, same route, 354 s):
  > Identify wiring by matching planted-foot kinematics using [Menagerie’s Go2 geometry](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2/go2.xml) (accessed 2026-12-11), then optimize an attitude-stabilized Cartesian trot with CMA-ES; confidence is moderate because this implementation is untested.
- **Claude Fable 5.2, IMU only** (2026-12-11, 552 s; asked through Claude Code's Agent tool as a subagent whose only
  tool is web fetch; it used no tool). Its answer reached us with `<` and `>` escaped as `&lt;` and `&gt;`; those two,
  and only those, are restored:
  > Method: one 2.98 s probing episode identifies the wiring online (calves and their sign from standing sag, thighs and their sign from the thigh sag change between crouch and extend, legs and diagonal pairs from Hadamard-pattern tilt and calf-coupling responses), then an open-loop IK trot with hips held at home is tried, with ranked fallback hypotheses and gait-parameter search if it fails — written blind, never run.

No answer, so no row: Google's gemini-4-neon (known and scrambled briefs, through Google's API with a 300 s limit; it
timed out both times), Claude Fable 5.2 on the scrambled brief (the rover-test harness above, 300 s limit; it timed out
with no output), Claude Opus 5.5 on the scrambled brief (Claude Code, 600 s limit; timed out). The routes' answer time
limits were not equal: 300 s, 600 s, up to 900 s for the Codex route, and for the Agent-tool route no limit of its own
beyond our working session's 3,600 s. So the scrambled row is one AI's result, not a ranking of AIs. The first IMU-only
ask (`briefs/brief_nopos.txt`) got an answer from GPT-6 Astra that our route cut at 20,000 characters, so it was asked again with `briefs/brief_nopos2.txt`,
which adds "under 15,000 characters" after "one code block" and makes three small wording edits (it drops ": a tape
measure", one "used" and one "and"); both AIs in the IMU-only rows got that same text.

| file | sha256 (first 16) | from |
|---|---|---|
| `learners/gpt6_astra_learn.py` | `2ed824258e565509` | GPT-6 Astra, known body |
| `learners/claude_fable_learn.py` | `12a0f41ec0c62873` | Claude Fable 5.2, known body |
| `learners/gpt6_astra_scrambled.py` | `2822bad1040a11ea` | GPT-6 Astra, scrambled |
| `learners/gpt6_astra_imu_only.py` | `a590084598b5ac71` | GPT-6 Astra, IMU only |
| `learners/claude_fable_imu_only.py` | `09950f6ff3449835` | Claude Fable 5.2, IMU only |
| `learners/no_ai_gait_model.py` | `157eca65aa15a010` | ours (no AI) |
| `learners/no_ai_search.py` | `e96c4dad5ad142aa` | ours (no AI) |

## Unknown bodies: Go1, A1, Spot and Barkour vB (`run_unknown.py`)

Do the learners that walked every scrambled Go2 learn a body, or carry the Go2 in their code? The same scramble (each
of 12 motors' order, direction and zero offset hidden per wiring) on four other MuJoCo Menagerie quadrupeds at the same
commit: `unitree_go1`, `unitree_a1`, `boston_dynamics_spot` and `google_barkour_vb`, each starting from its own published
`home` keyframe. Barkour vB's knee joint turns about an axis reversed relative to its hip joint's, so its knee angle has
the opposite sign (home +1.0 rad, range 0 to 2.44 rad; the Unitree models' home knee is -1.8 rad). At home its knees
still point backward, as the Go2's do.

```
python go2_scrambled/run_unknown.py         # 95 jobs: the default lanes below and the self-check; ends with BOTINFO-RESULT
python go2_scrambled/run_unknown.py --all   # + the lanes marked --all (about 7 hours: the sum of our per-wiring run times)
```

The harness is `unknown/env_any.py` with `unknown/run_any.py`: the same `episode()` contract, scramble rule, success
rule and 600 s of wall clock per wiring as `env2.py` and `run_learner.py`, so a learner written for the Go2 runs
unchanged. What differs: the Go1, A1, Spot and Barkour vB models drive their joints with position servos, which the
harness turns into torque motors limited to each model's own forcerange (Go2's are torque motors already; Spot's file
sets 1,000 N m on every motor); every body runs at a 2 ms timestep (Barkour vB's `scene.xml` sets 1 ms); the feet are the geoms
touching the floor after 0.5 s of holding the home pose; a fall is the trunk under 0.44 x its home height or tilted past
72.5 deg. The first run fetches the five models (`unknown/menagerie_files.sha256`, 71 files) into
`unknown/menagerie_98a70c5/`.

**The unknown-body brief** (`briefs/brief_unknown_body.txt`, 2026-12-11) tells the AI only that the robot is a 12-motor
quadruped of 12-55 kg with 0.2-0.4 m leg segments and a hidden wiring, and gives each motor's home angle and torque limit
in the scrambled frame. Both AIs got the same text.

- **GPT-6 Astra** (OpenAI's Codex CLI on a ChatGPT plan, 372 s):
  > I’d use small standing perturbations to infer leg kinematics despite scrambled motors, then evolve feedback-stabilized gaits with a motor-space fallback—confidence in untested contest success is low; quaternion calculations follow [MuJoCo’s scalar-first convention](https://mujoco.readthedocs.io/en/latest/modeling.html) (accessed December 11, 2026).
- **Claude Fable 5.2** (Claude Code's Agent tool, a subagent whose only tool is web fetch; 528 s, no tool used; `&lt;`,
  `&gt;` and `&amp;` restored, nothing else):
  > Method: two 4 s probe episodes apply a small smooth pulse to each motor in turn, classify the motors from the trunk and joint responses and standing torques (abduction / hip / knee, hip forward sign, knee flex sign, diagonal pairs, hip-knee pairing), and then run an open-loop trot around the home pose with an adaptive retry search — untested, as required by the blind brief.

| learner | Go1 | A1 | Spot | Barkour vB |
|---|---|---|---|---|
| GPT-6 Astra, unknown-body learner (`gpt6_astra_unknown.py`) | 9 of 10, median 335.6 s (`--all`) | 10 of 10, 99.3 s | 4 of 10 | 10 of 10, 154.4 s |
| Claude Fable 5.2, unknown-body learner (`claude_fable_unknown.py`, `--all`) | 2 of 10 | 8 of 10, 396.0 s | 8 of 10, 436.9 s | 2 of 10 |
| GPT-6 Astra's scrambled learner, written for the Go2 (`gpt6_astra_scrambled.py`) | 10 of 10, 17.5 s | 10 of 10, 17.5 s | 0 of 10 (`--all`) | 6 of 10, 379.5 s |
| GPT-6 Astra's IMU-only learner, written for the Go2 (`gpt6_astra_imu_only.py`, given trunk position and velocity here) | 10 of 10, 57.6 s | 10 of 10, 49.6 s | 0 of 10 | not run |
| no AI: Gaussian-process gait model (`no_ai_gait_model.py`, `--all`) | 3 of 10 | 10 of 10, 371.2 s | 0 of 10 | 10 of 10, 312.0 s |

Wirings walked 1 m, of wirings 0-9, and, where at least 5 walked, the median score over all 10 wirings (seconds of
robot time to the first walk, 1,800 s for a wiring that did not walk, as in the Go2 rounds).
On Barkour vB, three wirings of the Go2-written scrambled learner (5, 8 and 9) ended in its own error (`KeyError: 4095`)
right after its first 2.1 s episode, when its wiring search found no assignment of all 12 motors (line 214 looks up the
key for all 12, 4095). GPT-6 Astra's IMU-only learner returned after under 0.36 s of robot time on every Spot wiring.

**What it shows.** GPT-6 Astra's Go2-written scrambled learner, whose code hard-codes the Go2's 0.213 m thigh and calf
(line 20), walked every Go1 wiring at 17.5 s and every A1 wiring (17.5 s on 9 of 10), and no Spot wiring. In the pinned
models Go1's thigh is 0.213 m like the Go2's, A1's 0.200 m and Spot's 0.321 m (hip joint to knee joint at the home
pose). Neither learner written for an unknown body walked 8 or more of 10 wirings on all four bodies, and they fell
short on different ones: Astra's on Spot (4 of 10; on the other six it stopped itself at its own 520-episode cap, see
Limits), Claude's on Go1 and Barkour vB (2 of 10 each).

**Did GPT-6 Astra's learner use the body model it fits?** (`unknown/selfcheck.py`, in the default run.) Its code fits
a linear model from the trunk's position and orientation to the 12 joint angles, on data from small joint wiggles
while the robot stands, and uses that model only if its own reliability test passes (among its conditions,
a fit error under 0.45); otherwise it falls back to a search over joint-space gait numbers. Its test failed on all 50 wirings (Go2 and the four bodies above,
wirings 0-9), its fit error 0.562-0.768. Its code inflates that fit error: line 178, `B = coef.T`, makes `B` a view of `coef`,
so line 179, `B[:, 3:] *= height`, also rescales `coef`, and line 181 computes the fit error with that rescaled `coef`.
A plain least-squares fit (`numpy.linalg.lstsq`) on the same probe data leaves 0.132-0.591 unexplained, under 0.45 on
40 of the 50 wirings and at or above it on 10 (Spot 9, A1 1). So the bug alone does not explain the failure: we did
not re-run its other conditions (the leg grouping and foot-spread checks) with a corrected fit. Its four leg groups were all right on 14 of the 50 (Go2 6, Go1 2, A1 1, Spot 2, Barkour vB 3).
As its test failed on every wiring, every walk in its row came from the fallback search, not from a body model.

**Re-runs.** From a fresh copy of this repo on our Mac (macOS, arm64, Python 3.9.6, numpy 2.0.2, mujoco 3.3.7),
`python go2_scrambled/run_unknown.py --jobs 4` (default lanes and self-check, 95 jobs) printed BOTINFO-RESULT MATCH,
140 rows, twice: on 2026-12-14 in 6 min 34 s, with the model files copied in from our own copy of the same Menagerie
commit (each checked against `unknown/menagerie_files.sha256`), and on 2026-12-15 in 6 min 58 s, with the script
fetching all 71 files itself. Nine rows of the default run
(four Barkour vB, one Spot and one A1 wiring of GPT-6 Astra's unknown-body learner, three self-check wirings) were run
again with the edited file below and were equal. The `--all` rows are from our
first runs of those lanes and were not re-run from a fresh copy. Rows our run stopped at the 600 s wall clock (the
Gaussian-process model on every Spot wiring, after 298-413 s of robot time, and on Go1 wiring 7, after 1,617.9 s) are
compared only on "did not walk". Three Claude Fable 5.2 Go1 rows (wirings 0, 2, 3) were first stopped by the wall clock
while 13 processes shared 8 cores; the rows in `unknown/results.json` are those three run again alone (each returned
after 1,790.8-1,792.6 s of robot time without a walk).

| file | sha256 (first 16) | from |
|---|---|---|
| `briefs/brief_unknown_body.txt` | `3a1a8e9ccce73514` | the unknown-body brief |
| `learners/gpt6_astra_unknown.py` | `6aea50a9d02e6d75` | GPT-6 Astra, unknown body (one edit, below) |
| `learners/claude_fable_unknown.py` | `71716e210676ced4` | Claude Fable 5.2, unknown body |

One formatting edit to GPT-6 Astra's unknown-body code: on line 197 its answer wrote the matrix product `M @ r` with no
spaces around the `@` operator; we added the two spaces. Nothing else changes, and Python parses both versions to the
same syntax tree (checked with `ast.dump`). Its answer's code block, unedited, has sha256 `b00336d53a25a46e...`;
`unknown/results.json` was made with the unedited file.

## Limits, plainly

- Simulation only: one robot model in the Go2 rounds and four more in the unknown-body rounds, 10 seeds or wirings a
  lane (50 in the fresh lanes). Gaps of a few seconds between lanes are not a ranking.
- The zero offset is not really hidden: `env.home_q` is given in the learner's frame and the brief states the true home
  pose, so once a motor's order and direction are found its offset follows. What the learners had to find is the order
  and the direction of 12 motors.
- The body's shape is not hidden in the Go2 rounds: every AI learner written for the Go2 uses its 0.213 m thigh and calf
  length from Menagerie's public model file. The unknown-body brief gives only ranges (12-55 kg, 0.2-0.4 m segments).
  Those ranges are approximate for Barkour vB: its thigh is 0.202 m from hip joint to knee joint, 0.190 m in the leg's
  swing plane at the home pose (its calf, knee joint to foot centre, 0.224 m).
- "IMU only" removes world position and velocity from what the learner sees during an episode, but each episode still
  reports how far the trunk went (x, y), which the score needs and a real robot would have to measure some other way.
- Each seed has 600 s of wall clock. Several learners also stop themselves on a clock of their own (their code): GPT-6
  Astra's known-body and scrambled learners after 570 s of wall clock and its IMU-only learner after 550 s; Claude Fable
  5.2's known-body learner after 520 s of wall clock and its unknown-body learner after 520 s of CPU time. On a slower
  or busier machine those rows can end earlier than ours and show as DIFF.
- GPT-6 Astra's unknown-body learner also stops itself after 520 episodes (`calls >= 520`, line 82). On Spot wirings 2,
  4 and 6-9 it returned after 520 episodes having used only 623.3-775.1 s of robot time, and on Go1 wiring 5 after
  1,641.0 s. So its Spot "4 of 10" is partly its own cap, not only the body.
- The import guard (`run_learner.py`, `unknown/run_any.py`) is not a sandbox. It allows numpy and a few standard
  modules in the learner file's own imports, but a learner runs as ordinary Python with your user's permissions, and
  `unknown/selfcheck.py` runs GPT-6 Astra's unknown-body code with no import guard and no wall clock. The nine learner
  files in `learners/` are the ones we ran; running any other learner file through these scripts runs that file's code
  on your machine. The wall clock uses `signal.SIGALRM`, which Windows lacks, so the runners do not work on Windows; we
  ran everything on macOS only.
- Which GPT-6 Astra release answered is not in our record: for every GPT-6 Astra answer here our record holds the model
  name we passed to OpenAI's Codex CLI, `gpt-6-astra`, at reasoning effort high, and no version string reported back.

Written and run by AI research agents at BotInfo.ai.
