"""Habits as Code: propose (LLM) -> compile -> verify -> repair, with a posterior over a beam of programs.

* Evidence is executed, not summarised: every candidate program is run on ALL past evidence and scored.
* log P(p | E) = -lam*|p| + sum_e log L(e | p),  L = 1-eps_type if p(x,c)==d else eps_type/(K-1).
* The agent acts by executing the MAP program. The posterior (softmax over the beam) only measures uncertainty.
* The LLM proposes programs / invents predicates; the interpreter-driven search enumerates rule positions,
  destinations, deletions and default changes (repair search).
* LLM is called (a) once to bootstrap, (b) only when a correction contradicts the MAP program.
"""
import time
import numpy as np
from . import dsl, prompts as P
from .llm import parse_json
from .methods import Method, DSLWorker, CTX_OPTS, literal_pool


class HabitsAsCode(Method):
    name = "hac"

    def __init__(self, *a, use_llm=True, invent=True, define=True, n_propose=3, beam=8, lam=1.0, eps_obs=0.10, eps_corr=0.02,
                 max_steps=12, n_new_preds=3, max_cx=25, max_invented=60, **k):
        super().__init__(*a, **k)
        self.use_llm, self.invent = use_llm, invent and use_llm
        self.allow_define = define and use_llm
        self.uses_llm = use_llm
        self.n_propose, self.B, self.lam = n_propose, beam, lam
        self.eps = {"observation": eps_obs, "correction": eps_corr, "accept": eps_corr}
        self.max_steps, self.n_new_preds, self.max_cx, self.max_invented = max_steps, n_new_preds, max_cx, max_invented
        self.K = len(self.dests)
        self.w = DSLWorker(self)
        self.batch = dsl.Batch([], self.table)
        self.y = np.zeros(0, np.int16)
        self.a = np.zeros(0); self.b = np.zeros(0)           # per-evidence log-lik if correct / wrong
        self.beam = []                                         # list of (score, Program)
        self.bootstrapped = False
        self.log = {"llm_triggers": 0, "search_time": 0.0, "map_changes": 0}
        self._conds = None

    # ------------------------------------------------------------------ scoring
    def _ll_vectors(self, e):
        eps = self.eps[e["type"]]
        return np.log(1 - eps), np.log(eps / (self.K - 1))

    def score(self, prog):
        if self.batch.n == 0:
            return -self.lam * prog.size()
        pred = self.batch.run((prog), self.didx)
        return float(np.where(pred == self.y, self.a, self.b).sum()) - self.lam * prog.size()

    def _add_beam(self, progs):
        seen = {p.key() for _, p in self.beam}
        for p in progs:
            if p.key() not in seen:
                self.beam.append((self.score(p), p)); seen.add(p.key())
        self.beam.sort(key=lambda x: -x[0])
        self.beam = self.beam[:self.B]

    def rescore(self):
        self.beam = sorted(((self.score(p), p) for _, p in self.beam), key=lambda x: -x[0])

    @property
    def map(self):
        return self.beam[0][1] if self.beam else dsl.Program([], self.dests[0])

    def posterior(self):
        if not self.beam:
            return []
        s = np.array([x[0] for x in self.beam]); p = np.exp(s - s.max()); return (p / p.sum()).tolist()

    # ------------------------------------------------------------------ symbolic repair search
    def conds(self):
        if self._conds is None:
            base = literal_pool(self.schema)
            self._conds = [c + x for c in base for x in CTX_OPTS] + [x for x in CTX_OPTS[1:]]
        return self._conds

    def _cost(self, cond):
        return dsl.RULE_COST + sum(l.cost() for l in cond)

    def local_search(self, prog, max_steps=None):
        """Greedy best-improvement over: insert rule (cond, dest, position), insert single-object exception,
        delete rule, change rule destination, drop a literal, change default."""
        if self.batch.n == 0:
            return prog
        t0 = time.time()
        cur, cur_s = prog.copy(), self.score(prog)
        conds = self.conds()
        M = np.stack([self.batch.cond(c) for c in conds]) if conds else np.zeros((0, self.batch.n), bool)
        Ccost = np.array([self._cost(c) for c in conds])
        Yw = np.zeros((self.batch.n, self.K)); Yw[np.arange(self.batch.n), self.y] = self.a - self.b
        for _ in range(max_steps or self.max_steps):
            best_s, best_p = cur_s, None
            pred = self.batch.run((cur), self.didx)
            ok = pred == self.y
            ll = np.where(ok, self.a, self.b)
            wrong = ~ok
            if not wrong.any():
                break
            # rule capture masks
            free = np.ones(self.batch.n, bool)
            frees = [free.copy()]; caps = []
            for r in cur.rules:
                hit = free & self.batch.cond(r.lits); caps.append(hit); free &= ~hit; frees.append(free.copy())
            # candidate conditions must cover >=1 currently-wrong item; plus single-object exceptions
            rel = M[:, wrong].any(1)
            Mi, ci_idx = M[rel], np.nonzero(rel)[0]
            ex_objs = sorted({self.batch.items[i][0] for i in np.nonzero(wrong)[0]})
            ex_conds = [(dsl.Lit("obj", "obj", "==", o),) + x for o in ex_objs for x in CTX_OPTS]
            Mex = np.stack([self.batch.cond(c) for c in ex_conds]) if ex_conds else np.zeros((0, self.batch.n), bool)
            Mall = np.concatenate([Mi, Mex]).astype(float) if len(Mex) else Mi.astype(float)
            costs = np.concatenate([Ccost[ci_idx], [self._cost(c) for c in ex_conds]])
            allconds = [conds[i] for i in ci_idx] + ex_conds
            base = self.b - ll                                   # per item: new-ll-if-wrong minus current
            for pos in range(len(cur.rules) + 1):
                S = Mall * frees[pos]                            # C x n  (items newly captured)
                gain = S @ Yw + (S @ base)[:, None] - self.lam * costs[:, None]   # C x K
                c, d = np.unravel_index(gain.argmax(), gain.shape)
                if cur_s + gain[c, d] > best_s + 1e-9:
                    p = cur.copy(); p.rules.insert(pos, dsl.Rule(allconds[c], self.dests[d]))
                    best_s, best_p = cur_s + gain[c, d], p
            # deletions / destination changes / literal drops / default change (full rescoring, few candidates)
            cands = []
            for i, r in enumerate(cur.rules):
                p = cur.copy(); del p.rules[i]; cands.append(p)
                ys = self.y[caps[i]]
                if len(ys):
                    for d in set(np.bincount(ys, minlength=self.K).argsort()[-2:]):
                        if self.dests[d] != r.dest:
                            p = cur.copy(); p.rules[i] = dsl.Rule(r.lits, self.dests[d]); cands.append(p)
                if len(r.lits) > 1:
                    for j in range(len(r.lits)):
                        p = cur.copy(); p.rules[i] = dsl.Rule(r.lits[:j] + r.lits[j + 1:], r.dest); cands.append(p)
            ys = self.y[frees[-1]]
            if len(ys):
                d = self.dests[np.bincount(ys, minlength=self.K).argmax()]
                if d != cur.default:
                    p = cur.copy(); p.default = d; cands.append(p)
            for p in cands:
                s = self.score(p)
                if s > best_s + 1e-9:
                    best_s, best_p = s, p
            if best_p is None:
                break
            cur, cur_s = best_p, best_s
        # prune unused definitions
        cur.defs = {k: v for k, v in cur.defs.items() if cur.uses(k)}
        for r in cur.rules:
            for l in r.lits:
                if l.kind == "attr" and l.name in self.w.defs:
                    cur.defs.setdefault(l.name, self.w.defs[l.name])
        self.log["search_time"] += time.time() - t0
        return cur

    # ------------------------------------------------------------------ LLM steps
    def _llm_propose(self):
        progs = self.w.propose(self.events, self.n_propose, t=self.t)
        self._conds = None  # invented predicates may have been added
        return progs

    def _llm_invent(self):
        prog = (self.map)
        pred = self.batch.run(prog, self.didx)
        wrong = np.nonzero(pred != self.y)[0]
        if not len(wrong) or len(self.w.defs) >= self.max_invented:
            return
        # prioritise reliable evidence, most recent first
        order = sorted(wrong, key=lambda i: (self.events[i]["type"] == "observation", -i))[:self.max_cx]
        lines = []
        for i in order:
            e = self.events[i]
            lines.append(f"{e['obj']} | {P.ctx_str(e['ctx'])} | {e['dest']} | {self.dests[pred[i]]} | "
                         f"{'user correction' if e['type'] != 'observation' else 'passive observation'}")
        out = self.llm(P.REPAIR_PREDICATES.format(dests=", ".join(self.dests), dsl=self.w.dsl_spec(), program=prog.text(),
                                                  counterexamples="\n".join(lines), k=self.n_new_preds),
                       tag="invent", max_tokens=800, t=self.t)
        try:
            preds = parse_json(out).get("predicates", [])[:self.n_new_preds]
        except Exception:
            preds = []
        for pr in preds:
            if isinstance(pr, dict) and pr.get("name") and pr.get("definition"):
                self.w.add_predicate(str(pr["name"]), str(pr["definition"]), t=self.t)
        self._conds = None

    def _llm_step(self):
        self.log["llm_triggers"] += 1
        new = self._llm_propose()
        if self.invent and self.beam:
            self._llm_invent()
        self.rescore()
        cands = [self.local_search(p) for p in new] + [self.local_search(p) for _, p in self.beam[:3]]
        self._add_beam(new + cands)

    def _bootstrap(self):
        self.bootstrapped = True
        if self.use_llm:
            self.log["llm_triggers"] += 1
            new = self._llm_propose()
            self._add_beam(new + [self.local_search(p) for p in new])
        if not self.beam:
            self._add_beam([dsl.Program([], self.dests[0])])

    # ------------------------------------------------------------------ protocol
    def act(self, obj, ctx):
        if not self.bootstrapped:
            self._bootstrap()
        return dsl.run((self.map), obj, ctx, self.table)

    def observe(self, ev):
        super().observe(ev)
        if not self.bootstrapped:
            self._bootstrap()
        old_map = self.map.key()
        contradicts = ev["type"] == "correction" and dsl.run((self.map), ev["obj"], ev["ctx"], self.table) != ev["dest"]
        self.batch.extend([(ev["obj"], ev["ctx"])])
        self.y = np.append(self.y, np.int16(self.didx[ev["dest"]]))
        a, b = self._ll_vectors(ev)
        self.a = np.append(self.a, a); self.b = np.append(self.b, b)
        self.rescore()
        if contradicts and self.use_llm:
            self._llm_step()
        else:  # execution-only update: rescore + cheap symbolic repair of the MAP program
            self._add_beam([self.local_search(self.map, max_steps=4)])
        if self.map.key() != old_map:
            self.log["map_changes"] += 1

    def predict(self, items, tag="eval"):
        if not self.bootstrapped:
            self._bootstrap()
        prog = (self.map)
        return [dsl.run(prog, o, c, self.table) for o, c in items]

    def snapshot(self):
        post = self.posterior()
        return {"program": (self.map).text(), "map_score": self.beam[0][0] if self.beam else None,
                "posterior": post, "map_mass": post[0] if post else None,
                "entropy": float(-sum(p * np.log(p + 1e-12) for p in post)),
                "beam": [p.text() for _, p in self.beam], "dsl_stats": dict(self.w.stats),
                "invented": dict(self.w.defs), **self.log}
