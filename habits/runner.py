"""Online protocol: one (method, task, seed, setting) run. Saves events, checkpoint evaluations, memory snapshots,
all LLM prompts/outputs (llm.jsonl.gz) and token accounting.

python -m habits.runner --method summary --task t1/p1 --seed 0 --out runs/test
"""
import argparse, json, os, time, traceback
from . import tasks, dsl
from .simuser import SimUser, CTXS, first_match
from .methods import ZeroShot, RawHistory, Summary, LLMProgram, Rivest
from .hac import HabitsAsCode

METHODS = {
    "zeroshot": (ZeroShot, {}),
    "raw": (RawHistory, {}),
    "raw_8k": (RawHistory, {"budget_chars": 26000}),                # ~8k-token history budget (most recent events)
    "summary": (Summary, {}),
    "llmprog": (LLMProgram, {}),
    "rivest": (Rivest, {}),
    "hac": (HabitsAsCode, {}),
    "hac_nodefine": (HabitsAsCode, {"invent": False, "define": False}),  # no predicate invention at all
    "hac_nollm": (HabitsAsCode, {"use_llm": False}),
}


def make_method(name, world, cond, llm, params=None):
    cls, kw = METHODS[name]
    kw = {**kw, **(params or {})}
    schema = tasks.schema_for(world, cond)
    table = tasks.table_for(world, cond)
    return cls(world, schema, table, llm, cond, **kw)


def eval_sets(task, world, gt_table, final=False, only=None):
    gt = task["prog"]
    sets = {"unseen": [(o, c) for o in world["split"]["unseen"] for c in CTXS]}
    if task.get("critical_rule") is not None:
        i = task["critical_rule"]
        sets["critical"] = [(o, c) for o in world["split"]["seen"] + world["split"]["unseen"] for c in CTXS
                            if first_match(gt, o, c, gt_table) == i]
    if final:
        sets["seen"] = [(o, c) for o in world["split"]["seen"] for c in CTXS]
    if only:
        sets = {k: v for k, v in sets.items() if k in only}
    return sets


def run(method, task_id, seed, out, cond="basic", oneoff=0.10, horizon=200, checkpoints=(10, 20, 50, 100, 150, 200),
        rule_control=None, params=None, eval_seen=True, p_obs=0.7, eval_only=None):
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "metrics.json")):
        return json.load(open(os.path.join(out, "metrics.json")))
    for f in ("events.jsonl", "checkpoints.jsonl", "llm.jsonl.gz"):
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    world = tasks.load_world()
    gt_table = tasks.oracle_table(world)
    task = tasks.load_task(task_id)
    cfg = dict(method=method, task=task_id, seed=seed, cond=cond, oneoff=oneoff, horizon=horizon,
               checkpoints=list(checkpoints), rule_control=rule_control, params=params, p_obs=p_obs, eval_only=eval_only)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    llm = None
    if METHODS[method][0].uses_llm and (params or {}).get("use_llm", METHODS[method][1].get("use_llm", True)):
        from .llm import LLM
        llm = LLM(log_path=os.path.join(out, "llm.jsonl.gz"), seed=seed)
    agent = make_method(method, world, cond, llm, params)
    sim = SimUser(task["prog"], world, gt_table, seed=1000 * seed + 17, oneoff=oneoff, p_obs=p_obs,
                  rule_control=tuple(rule_control) if rule_control else None)
    t0 = time.time()
    fe = open(os.path.join(out, "events.jsonl"), "w")
    fc = open(os.path.join(out, "checkpoints.jsonl"), "w")

    def evaluate(t, final=False):
        sets = eval_sets(task, world, gt_table, final=final and eval_seen, only=eval_only)
        res = {"t": t}
        for name, items in sets.items():
            preds = agent.predict(items, tag=f"eval_{name}")
            truth = [dsl.run(task["prog"], o, c, gt_table) for o, c in items]
            res[name] = {"acc": sum(p == y for p, y in zip(preds, truth)) / len(items), "n": len(items),
                         "preds": preds}
        res["llm"] = {k: dict(v) for k, v in (llm.stats.items() if llm else [])}
        res["snapshot"] = agent.snapshot()
        res["wall"] = time.time() - t0
        fc.write(json.dumps(res) + "\n"); fc.flush()
        return res

    cps = {}
    events = []
    for t in range(1, horizon + 1):
        ev = sim.step(agent.act)
        agent.observe(ev)
        events.append(ev)
        fe.write(json.dumps(ev) + "\n"); fe.flush()
        if t in checkpoints:
            cps[t] = evaluate(t, final=(t == horizon))
    # accident probes: does the method adopt the one-off destination for that object & context?
    oneoffs = [e for e in events if e.get("oneoff")]
    probe = {}
    if oneoffs:
        preds = agent.predict([(e["obj"], e["ctx"]) for e in oneoffs], tag="eval_oneoff")
        probe = {"n": len(oneoffs), "adopted": sum(p == e["dest"] for p, e in zip(preds, oneoffs)) / len(oneoffs),
                 "correct": sum(p == e["truth"] for p, e in zip(preds, oneoffs)) / len(oneoffs),
                 "items": [{"obj": e["obj"], "ctx": e["ctx"], "oneoff_dest": e["dest"], "truth": e["truth"], "pred": p}
                           for p, e in zip(preds, oneoffs)]}
    agent_turns = [e for e in events if e["type"] in ("accept", "correction")]
    metrics = {
        **cfg,
        "curve": {t: {k: v["acc"] for k, v in r.items() if isinstance(v, dict) and "acc" in v} for t, r in cps.items()},
        "n_corrections": sum(e["type"] == "correction" for e in events),
        "n_agent_turns": len(agent_turns),
        "agent_correct": [e["type"] == "accept" for e in agent_turns],
        "n_oneoff": len(oneoffs),
        "oneoff_probe": {k: v for k, v in probe.items() if k != "items"},
        "llm": {k: dict(v) for k, v in (llm.stats.items() if llm else [])},
        "wall": time.time() - t0,
    }
    json.dump(probe, open(os.path.join(out, "oneoff_probe.json"), "w"), indent=1)
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True); ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--cond", default="basic"); ap.add_argument("--oneoff", type=float, default=0.10)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--rule_control", default=None, help="i,f")
    a = ap.parse_args()
    rc = [int(a.rule_control.split(",")[0]), float(a.rule_control.split(",")[1])] if a.rule_control else None
    m = run(a.method, a.task, a.seed, a.out, cond=a.cond, oneoff=a.oneoff, horizon=a.horizon, rule_control=rc)
    print(json.dumps({k: m[k] for k in ("curve", "n_corrections", "wall")}, indent=1))
