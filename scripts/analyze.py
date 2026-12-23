"""Compute the paper's numbers from per-run metrics. Test users only (dev users t1/p0, t2/g00-g05 are excluded).
Mean [bootstrap 95% CI] over (user, seed) runs; HaC vs. a baseline is paired by (user, seed) with a sign test.

python scripts/analyze.py                         # our runs (results/runs) -> results/<EXP>.csv
python scripts/analyze.py --runs runs             # your own runs from run_exp.py -> runs/<EXP>.csv
python scripts/analyze.py --runs runs main rare   # selected experiments

Each CSV row is one number: metric value (`vs` empty) or HaC minus the baseline in `vs` (with wins, losses, p).
"""
import argparse, csv, glob, json, os, sys
from math import comb
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from habits import tasks

EXPS = ["main", "rare", "accidents", "long", "names"]
ORDER = ["zeroshot", "raw", "raw_8k", "summary", "llmprog", "rivest", "hac_nollm", "hac_nodefine", "hac"]
COLS = ["suite", "setting", "method", "vs", "metric", "n", "mean", "ci_lo", "ci_hi", "wins", "losses", "p"]


def boot(xs, rng, n=2000):
    xs = np.asarray(xs, float)
    bs = rng.choice(xs, (n, len(xs))).mean(1)
    return xs.mean(), *np.percentile(bs, [2.5, 97.5])


def load(root, exp):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, exp, "*", "*", "*", "s*", "metrics.json"))):
        m = json.load(open(f))
        m["setting"], m["suite"] = f.split(os.sep)[-5], m["task"].split("/")[0]
        if tasks.load_task(m["task"])["split"] == "test":
            rows.append(m)
    return rows


# ---- metrics (fn(run) -> number) ----
def final(key="unseen"):
    """Accuracy at the last checkpoint: 'unseen' = held-out objects, 'critical' = the rare rule."""
    return lambda m: m["curve"][str(max(int(k) for k in m["curve"]))][key]


def corrections_to(m, target=0.8, window=10):
    """Corrections received before the agent is right on >= 80% of its last 10 placements."""
    ok, corr = m["agent_correct"], 0
    for i, c in enumerate(ok):
        if i + 1 >= window and np.mean(ok[i + 1 - window:i + 1]) >= target:
            return corr
        corr += (not c)
    return corr


def tokens_m(m):
    """LLM tokens (millions) spent by the agent itself (evaluation queries excluded)."""
    return sum(s["prompt_tokens"] + s["completion_tokens"] for t, s in m.get("llm", {}).items() if not t.startswith("eval")) / 1e6


METRICS = {
    "unseen_acc": final("unseen"),
    "rare_rule_acc": final("critical"),
    "corrections_to_80": corrections_to,
    "accidents_per_run": lambda m: m["n_oneoff"],
    "accidents_repeated": lambda m: m["oneoff_probe"]["adopted"],
    "agent_llm_tokens_M": tokens_m,
}
# experiment -> (metrics reported, metrics compared HaC vs. baseline, baselines)
TABLES = {
    "main": (["unseen_acc", "corrections_to_80"], ["unseen_acc"], ORDER),
    "rare": (["rare_rule_acc"], ["rare_rule_acc"], ["raw"]),
    "accidents": (["accidents_per_run", "accidents_repeated"], [], []),
    "long": (["unseen_acc", "rare_rule_acc", "agent_llm_tokens_M"], ["unseen_acc", "rare_rule_acc"], ORDER),
    "names": (["unseen_acc"], [], []),
}


def by(rows, **kw):
    return [m for m in rows if all(m[k] == v for k, v in kw.items())]


def analyze(rows, exp, rng):
    report, compare, baselines = TABLES[exp]
    out = []
    groups = sorted({(m["suite"], m["setting"]) for m in rows})
    for suite, setting in groups:
        G = by(rows, suite=suite, setting=setting)
        methods = [x for x in ORDER if by(G, method=x)]
        for x in methods:
            ms = by(G, method=x)
            for k in report:
                mean, lo, hi = boot([METRICS[k](m) for m in ms], rng)
                out.append(dict(suite=suite, setting=setting, method=x, metric=k, n=len(ms), mean=mean, ci_lo=lo, ci_hi=hi))
        for x in methods:
            if x == "hac" or x not in baselines or not by(G, method="hac"):
                continue
            for k in compare:
                fn = METRICS[k]
                a = {(m["task"], m["seed"]): fn(m) for m in by(G, method="hac")}
                b = {(m["task"], m["seed"]): fn(m) for m in by(G, method=x)}
                d = np.array([a[q] - b[q] for q in sorted(set(a) & set(b))])
                w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
                p = min(1.0, 2 * sum(comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l)) if w + l else 1.0
                mean, lo, hi = boot(d, rng)
                out.append(dict(suite=suite, setting=setting, method="hac", vs=x, metric=k, n=len(d),
                                mean=mean, ci_lo=lo, ci_hi=hi, wins=w, losses=l, p=p))
    return out


def show(exp, out):
    print(f"\n== {exp} ==")
    for r in out:
        name = f"{r['method']} - {r['vs']}" if r.get("vs") else r["method"]
        tail = f"  W/L {r['wins']}/{r['losses']}  p={r['p']:.2g}" if r.get("vs") else ""
        print(f"{r['suite']:3} {r['setting']:9} {name:22} {r['metric']:19} {r['mean']:8.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]  n={r['n']}{tail}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="*", default=EXPS)
    ap.add_argument("--runs", default=os.path.join(tasks.ROOT, "results", "runs"))
    ap.add_argument("--out", default=None, help="default: results/ for our runs, else the --runs folder")
    a = ap.parse_args()
    a.out = a.out or (os.path.join(tasks.ROOT, "results") if a.runs == ap.get_default("runs") else a.runs)
    os.makedirs(a.out, exist_ok=True)
    for e in a.exps:
        rows = load(a.runs, e)
        if not rows:
            print(e, "no runs"); continue
        out = analyze(rows, e, np.random.default_rng(0))
        with open(os.path.join(a.out, f"{e}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            for r in out:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        show(e, out)
