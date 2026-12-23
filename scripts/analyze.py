"""Summarize runs/<EXP> into results/<EXP>.md. Test users only (dev users t1/p0, t2/g00-g05 are excluded).
Mean [bootstrap 95% CI] over (user, seed) runs; HaC vs. baseline is paired by (user, seed) with a sign test.

python scripts/analyze.py [main rare accidents long names]
"""
import glob, json, os, sys
from math import comb
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from habits import tasks

OUT = os.path.join(tasks.ROOT, "results")
RNG = np.random.default_rng(0)


def boot(xs, n=2000):
    xs = np.asarray(xs, float)
    bs = RNG.choice(xs, (n, len(xs))).mean(1)
    return xs.mean(), *np.percentile(bs, [2.5, 97.5])


def fmt(m, lo, hi, scale=100):
    return f"{scale * m:.1f} [{scale * lo:.1f}, {scale * hi:.1f}]"


def load(exp):
    rows = []
    for f in sorted(glob.glob(os.path.join(tasks.ROOT, "runs", exp, "*", "*", "*", "s*", "metrics.json"))):
        m = json.load(open(f))
        m["setting"], m["dir"] = f.split(os.sep)[-5], os.path.dirname(f)
        m["suite"] = m["task"].split("/")[0]
        if tasks.load_task(m["task"])["split"] == "test":
            rows.append(m)
    return rows


def final(m, key="unseen"):
    return m["curve"][str(max(int(k) for k in m["curve"]))][key]


def corrections_to(m, target=0.8, window=10):
    """Corrections received before the agent is right on >= 80% of its last 10 placements."""
    ok, corr = m["agent_correct"], 0
    for i, c in enumerate(ok):
        if i + 1 >= window and np.mean(ok[i + 1 - window:i + 1]) >= target:
            return corr
        corr += (not c)
    return corr


def tokens(m):
    """LLM tokens spent by the agent itself (evaluation queries excluded)."""
    return sum(s["prompt_tokens"] + s["completion_tokens"] for t, s in m.get("llm", {}).items() if not t.startswith("eval"))


def paired(A, B, fn):
    a = {(m["task"], m["seed"]): fn(m) for m in A}
    b = {(m["task"], m["seed"]): fn(m) for m in B}
    d = np.array([a[k] - b[k] for k in sorted(set(a) & set(b))])
    w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    p = min(1.0, 2 * sum(comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l)) if w + l else 1.0
    return f"{fmt(*boot(d))} | {w}/{l} | {p:.2g}"


def by(rows, **kw):
    return [m for m in rows if all(m[k] == v for k, v in kw.items())]


def methods_in(rows, order):
    return [x for x in order if by(rows, method=x)]


ORDER = ["zeroshot", "raw", "raw_8k", "summary", "llmprog", "rivest", "hac_nollm", "hac_nodefine", "hac"]


def report_main(rows):
    L = ["# Main comparison (Table 1): 200 turns, 10% accidents\n"]
    for suite in ["t1", "t2"]:
        R = by(rows, suite=suite)
        L += [f"\n## {suite.upper()}\n", "| method | runs | unseen acc @200 | corrections to 80% |", "|---|---|---|---|"]
        for x in methods_in(R, ORDER):
            ms = by(R, method=x)
            L.append(f"| {x} | {len(ms)} | {fmt(*boot([final(m) for m in ms]))} | {np.mean([corrections_to(m) for m in ms]):.1f} |")
        L += ["\nPaired HaC - baseline, unseen acc @200:\n", "| baseline | diff | wins/losses | sign-test p |", "|---|---|---|---|"]
        for x in methods_in(R, ORDER):
            if x != "hac":
                L.append(f"| {x} | {paired(by(R, method='hac'), by(R, method=x), final)} |")
    return L


def report_rare(rows):
    L = ["# Rare rule (Fig. 3a): accuracy on the rare rule at turn 200, by how often it fires\n",
         "| method | 20% | 5% | 2% |", "|---|---|---|---|"]
    fs = ["freq0.2", "freq0.05", "freq0.02"]
    for x in methods_in(rows, ORDER):
        L.append(f"| {x} | " + " | ".join(fmt(*boot([final(m, 'critical') for m in by(rows, method=x, setting=f)])) for f in fs) + " |")
    L += ["\nPaired HaC - raw history:\n", "| fires on | diff | wins/losses | sign-test p |", "|---|---|---|---|"]
    for f in fs:
        L.append(f"| {f[4:]} | {paired(by(rows, method='hac', setting=f), by(rows, method='raw', setting=f), lambda m: final(m, 'critical'))} |")
    return L


def report_accidents(rows):
    L = ["# Accidents (Fig. 3b): share of one-time accidents the agent repeats at turn 200 (lower is better)\n",
         "| method | runs | accidents per run | repeated |", "|---|---|---|---|"]
    for x in methods_in(rows, ORDER):
        ms = by(rows, method=x)
        L.append(f"| {x} | {len(ms)} | {np.mean([m['n_oneoff'] for m in ms]):.1f} | {fmt(*boot([m['oneoff_probe']['adopted'] for m in ms]))} |")
    return L


def report_long(rows):
    L = ["# Long use (Fig. 4): 1000 turns, 10% accidents\n",
         "| method | runs | unseen acc @1000 | rare rule @1000 | agent LLM tokens (M) |", "|---|---|---|---|---|"]
    for x in methods_in(rows, ORDER):
        ms = by(rows, method=x)
        L.append(f"| {x} | {len(ms)} | {fmt(*boot([final(m) for m in ms]))} | {fmt(*boot([final(m, 'critical') for m in ms]))} | "
                 f"{np.mean([tokens(m) for m in ms]) / 1e6:.2f} |")
    L += ["\nPaired HaC - baseline at turn 1000:\n", "| baseline | unseen diff | W/L | p | rare-rule diff | W/L | p |",
          "|---|---|---|---|---|---|---|"]
    for x in methods_in(rows, ORDER):
        if x != "hac":
            A, B = by(rows, method="hac"), by(rows, method=x)
            L.append(f"| {x} | {paired(A, B, final)} | {paired(A, B, lambda m: final(m, 'critical'))} |")
    return L


def report_names(rows):
    L = ["# What the LLM adds (Table 2): unseen acc @200\n", "| method | object names only | true attributes |", "|---|---|---|"]
    for x in methods_in(rows, ORDER):
        cells = [fmt(*boot([final(m) for m in ms])) if (ms := by(rows, method=x, setting=c)) else "-" for c in ["names", "oracle"]]
        L.append(f"| {x} | " + " | ".join(cells) + " |")
    L.append("\nhac_nollm = search only; hac_nodefine = LLM proposals without new concepts; hac = full method.")
    return L


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for e in sys.argv[1:] or ["main", "rare", "accidents", "long", "names"]:
        rows = load(e)
        if not rows:
            print(e, "no runs"); continue
        txt = "\n".join(globals()[f"report_{e}"](rows)) + f"\n\n_{len(rows)} test runs._\n"
        open(os.path.join(OUT, f"{e}.md"), "w").write(txt)
        print(f"{e}: {len(rows)} runs -> results/{e}.md")
