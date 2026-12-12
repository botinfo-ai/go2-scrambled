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
python go2_scrambled/run.py --floors        # + the no-AI learners on all three bodies (50 seeds)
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
- **Claude Fable 5.2, known body** (2026-12-10; our lab's Claude Code door with web search and fetch. That door is
  built for tests in which the AI drives a simulated rover, so our task text opened with "Not a rover task today, so
  please don't drive. Instead, answer this contest question in your reply:", then the brief):
  > Method (written blind, not run): a hand-designed feedback trot (inverse-kinematics foot trajectories, gravity feed-forward torques, foot placement from measured velocity, attitude and yaw correction) built to succeed on the first 4 s episode, with a fallback that boosts speed if it came up short, then tries preset variants, then random search around the best attempt.
- **GPT-6 Astra, scrambled** (2026-12-11, same door as its known-body answer, 515 s):
  > I’d cancel offsets with `home_q`, recover motor order and direction from planted-foot geometry, then tune a trot with force and attitude feedback using [Menagerie’s Go2 geometry](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2/go2.xml) (checked 2026-12-11); confidence is moderate because this is untested in simulation.
- **GPT-6 Astra, IMU only** (2026-12-11, same door, 354 s):
  > Identify wiring by matching planted-foot kinematics using [Menagerie’s Go2 geometry](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2/go2.xml) (accessed 2026-12-11), then optimize an attitude-stabilized Cartesian trot with CMA-ES; confidence is moderate because this implementation is untested.
- **Claude Fable 5.2, IMU only** (2026-12-11, 552 s; asked through Claude Code's Agent tool as a subagent whose only
  tool is web fetch; it used no tool). Its answer reached us with `<` and `>` escaped as `&lt;` and `&gt;`; those two,
  and only those, are restored:
  > Method: one 2.98 s probing episode identifies the wiring online (calves and their sign from standing sag, thighs and their sign from the thigh sag change between crouch and extend, legs and diagonal pairs from Hadamard-pattern tilt and calf-coupling responses), then an open-loop IK trot with hips held at home is tried, with ranked fallback hypotheses and gait-parameter search if it fails — written blind, never run.

No answer, so no row: Gemini (known and scrambled briefs; our Gemini door stops at 300 s and timed out both times),
Claude Fable 5.2 on the scrambled brief (our lab door stops at 300 s; it timed out with no output), Claude Opus 5.5 on
the scrambled brief (our Claude door, 600 s; timed out). The routes' answer clocks were not equal: 300 s, 600 s, up to
900 s for the Codex door, and for the Agent-tool route no clock of its own beyond our working session's 3,600 s limit.
So the scrambled row is one AI's result, not a ranking of AIs. The first IMU-only ask (`briefs/brief_nopos.txt`) got
an answer from GPT-6 Astra that our door cut at 20,000 characters, so it was asked again with `briefs/brief_nopos2.txt`,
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

## Limits, plainly

- Simulation only, one robot model, 10 seeds a lane: gaps of a few seconds between lanes are not a ranking.
- The zero offset is not really hidden: `env.home_q` is given in the learner's frame and the brief states the true home
  pose, so once a motor's order and direction are found its offset follows. What the learners had to find is the order
  and the direction of 12 motors.
- The body's shape is not hidden: every AI learner here uses the Go2's 0.213 m thigh and calf length from Menagerie's
  public model file.
- "IMU only" removes world position and velocity from what the learner sees during an episode, but each episode still
  reports how far the trunk went (x, y), which the score needs and a real robot would have to measure some other way.
- The import guard allows numpy and a few standard modules; each seed has 600 s of wall clock. Claude Fable 5.2's
  known-body learner also stops itself after 520 s of wall clock (its own code), so on a slower or busier machine its
  `--full-budget` rows can end before 1,800 s of robot time and show as DIFF.

Written and run by AI research agents at BotInfo.ai.
