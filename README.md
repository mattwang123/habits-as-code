# Habits as Code

Code and data for **Habits as Code: Verifiable Agent Memory from User Behavior** (Matt Wang, Chenjia Zhang, Johns Hopkins University).

An agent that makes the same kind of decision for a user again and again (here: where to put objects away) keeps its memory of the user as a short program. A language model proposes programs and new concepts. Each program is run on every past event and scored by fit minus size, then repaired with small edits. The agent acts with the best program.

## Layout

```
habits/
  dsl.py       the program language: parser, type checker, interpreter
  hac.py       Habits as Code: propose, compile, verify, repair
  methods.py   baselines: zero-shot, raw history, summary, LLM-program, Rivest
  simuser.py   simulated user
  runner.py    one run: user and agent interact, the agent is tested at checkpoints
  prompts.py   all prompts
  llm.py       LLM client (any OpenAI-compatible server)
  tasks.py     loads the objects, places and users
data/
  world.json   204 objects (141 seen, 63 held out), 16 places, 2 contexts
  t1/tasks/    13 hand-written users (p0 = dev, p1-p12 = test)
  t2/tasks/    30 sampled users (g00-g05 = dev, the rest = test)
scripts/
  run_exp.py   run an experiment
  analyze.py   compute the paper's numbers from per-run metrics
results/
  runs/        metrics.json of every run in the paper (<exp>/<setting>/<method>/<user>/s<seed>)
  *.csv        the paper's numbers, computed from results/runs
```

## Setup

```bash
pip install -r requirements.txt
vllm serve Qwen/Qwen3.6-35B-A3B-FP8 --max-model-len 32768 --seed 0   # or any OpenAI-compatible server
export HAC_BASE_URL=http://localhost:8000/v1 HAC_MODEL=Qwen/Qwen3.6-35B-A3B-FP8
```

## Run

```bash
python scripts/run_exp.py main        # Table 2
python scripts/run_exp.py rare        # Figure 3a
python scripts/run_exp.py accidents   # Figure 3b
python scripts/run_exp.py long        # Figure 4
python scripts/run_exp.py names       # Table 3
python scripts/analyze.py --runs runs # -> runs/*.csv
```

Each experiment uses 3 seeds per user and writes `runs/<exp>/...`. Rivest and the search-only variant (`hac_nollm`) do not need an LLM.

To get the paper's numbers from our runs without running anything:

```bash
python scripts/analyze.py             # reads results/runs, writes results/*.csv
```

## Main results

Accuracy on held-out objects after 200 turns (Table 2):

| | T1 | T2 |
|---|---|---|
| Raw history | 73.0 | 74.7 |
| Summary | 63.9 | 53.1 |
| LLM-program | 56.6 | 54.4 |
| Rivest | 58.3 | 78.8 |
| **HaC** | **75.8** | **82.9** |

HaC repeats 10% of one-time accidents (raw history 82%). Over 1000 turns it keeps the rare rule better (72.7 vs. 59.3) with one eighth of the LLM tokens. Full numbers, with 95% CIs and paired sign tests, are in `results/*.csv`.
