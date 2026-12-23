"""Run one experiment from the paper. Finished runs are skipped, so the script can be restarted.

python scripts/run_exp.py <EXP> [--methods m1,m2] [--nproc 32] [--dry]

EXP        paper                      what changes
main       Table 1                    T1 + T2 users, 200 turns, 10% accidents
rare       Fig. 3a                    T1, the rare rule fires on 20% / 5% / 2% of turns, no accidents
accidents  Fig. 3b                    T1, 200 turns, 10% accidents (probe: is each accident repeated?)
long       Fig. 4                     T1, 1000 turns, 10% accidents
names      Table 2                    T1, object names only vs. true attributes

Output: runs/<EXP>/<setting>/<method>/<task>/s<seed>/{metrics.json, checkpoints.jsonl, events.jsonl, llm.jsonl.gz}
"""
import argparse, os, sys, time, traceback
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from habits import runner, tasks

SEEDS = [0, 1, 2]
CKPT = [10, 20, 50, 100, 150, 200]
# HaC hyperparameters, tuned on the dev users only (t1/p0, t2/g00-g05)
PARAMS = {"basic": {"lam": 2.0, "eps_obs": 0.05}, "names": {"lam": 2.0, "eps_obs": 0.05}, "oracle": {"lam": 2.0, "eps_obs": 0.3}}


def runs_for(exp, methods):
    T1 = tasks.list_tasks("t1")
    R = []

    def add(ms, ts, **kw):
        for m in ms:
            if methods and m not in methods:
                continue
            for t in ts:
                for s in SEEDS:
                    R.append(dict(method=m, task_id=t, seed=s, **kw))

    if exp == "main":
        add(["zeroshot", "raw", "summary", "llmprog", "rivest", "hac"], T1 + tasks.list_tasks("t2"),
            setting="main", cond="basic", oneoff=0.1, checkpoints=CKPT)
    elif exp == "rare":
        for f in [0.2, 0.05, 0.02]:
            add(["raw", "summary", "hac"], T1, setting=f"freq{f}", cond="basic", oneoff=0.0,
                checkpoints=[20, 50, 100, 200], rule_control=[0, f], eval_only=["critical"])
    elif exp == "accidents":
        add(["raw", "summary", "hac"], T1, setting="oneoff0.1", cond="basic", oneoff=0.1, checkpoints=CKPT)
    elif exp == "long":
        add(["hac", "raw", "raw_8k", "summary", "llmprog", "rivest"], T1, setting="h1000", cond="basic", oneoff=0.1,
            horizon=1000, checkpoints=[50, 100, 200, 500, 1000])
    elif exp == "names":
        # hac_nollm = search only; hac_nodefine = LLM proposals without new concepts; hac = full
        for m, c in [("rivest", "names"), ("hac_nollm", "names"), ("hac_nodefine", "names"), ("hac", "names"),
                     ("hac_nollm", "oracle"), ("hac", "oracle")]:
            add([m], T1, setting=c, cond=c, oneoff=0.1, checkpoints=CKPT)
    else:
        raise SystemExit(f"unknown experiment {exp}")
    for r in R:
        r["out"] = os.path.join(tasks.ROOT, "runs", exp, r.pop("setting"), r["method"], r["task_id"].replace("/", "_"), f"s{r['seed']}")
        r["params"] = PARAMS[r["cond"]] if r["method"].startswith("hac") else None
    return R


def _go(r):
    try:
        t0 = time.time()
        runner.run(**r)
        return r["out"], "ok", time.time() - t0
    except Exception:
        err = traceback.format_exc()
        os.makedirs(r["out"], exist_ok=True)
        open(os.path.join(r["out"], "error.txt"), "w").write(err)
        return r["out"], "error: " + err.strip().splitlines()[-1], 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp"); ap.add_argument("--methods", default=None)
    ap.add_argument("--nproc", type=int, default=32); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    R = runs_for(a.exp, a.methods.split(",") if a.methods else None)
    todo = [r for r in R if not os.path.exists(os.path.join(r["out"], "metrics.json"))]
    todo.sort(key=lambda r: {"summary": 0, "hac": 1, "hac_nodefine": 1, "llmprog": 2}.get(r["method"], 9))  # slow runs first
    print(f"{a.exp}: {len(R)} runs, {len(todo)} to do", flush=True)
    if a.dry:
        sys.exit()
    with Pool(a.nproc, maxtasksperchild=1) as p:
        for i, (out, st, dt) in enumerate(p.imap_unordered(_go, todo)):
            print(f"[{i + 1}/{len(todo)}] {st} {dt:.0f}s {out}", flush=True)
