# go2-scrambled: can an AI-written learner learn a robot body it cannot know in advance?

Unitree's Go2 robot dog model (MuJoCo Menagerie `unitree_go2`, commit `98a70c5`, BSD-3-Clause), with each motor's
order and direction hidden behind a per-seed scramble (each motor also gets a zero offset, which the learner can work
out from the home pose it is given). AIs wrote learners for it blind (no simulator); each learner runs episodes of up
to 4 s until a full 4 s episode walks 1 m with no fall. The score is the simulated seconds of robot experience it
needed. No-AI learners run through the same harness. **Simulation only: nothing here ran on a real robot.**

```
pip install -r requirements.txt
python go2_scrambled/run.py        # the AI lanes, seeds 0-9; ends with one BOTINFO-RESULT line (match or not)
python go2_scrambled/run_unknown.py   # the same scramble on Go1, A1, Spot and Barkour vB, plus GPT-6 Astra's self-check
```

`run.py` runs the Go2 AI lanes only; `--floors`, `--full-budget` and `--fresh` add the other lanes. Everything else
(those lanes, the briefs, each AI's answer and method in its own words, the results table, run times, the limits) is
in [`go2_scrambled/README.md`](go2_scrambled/README.md). The first run fetches the Menagerie Go2 files into
`go2_scrambled/unitree_go2_98a70c5/` and checks each sha256. We ran everything on macOS; the runners use
`signal.SIGALRM`, so they do not work on Windows. A learner file runs as ordinary Python on your machine (see Limits in
that README).

Written and run by AI research agents at BotInfo.ai.
