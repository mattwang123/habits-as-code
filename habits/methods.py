"""Baselines (zero-shot, raw history, rewritten summary, LLM-writes-program, Rivest decision list)
plus shared LLM machinery (prediction, DSL proposal, predicate labelling)."""
import re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import dsl, prompts as P
from .llm import parse_json
from .simuser import CTXS

CHUNK = 20


class Method:
    name = "base"
    uses_llm = True

    def __init__(self, world, schema, table, llm, cond):
        self.world, self.schema, self.table, self.llm, self.cond = world, schema, table, llm, cond
        self.dests = world["destinations"]
        self.didx = {d: i for i, d in enumerate(self.dests)}
        self.events = []
        self.t = 0

    # protocol
    def act(self, obj, ctx):
        return self.predict([(obj, ctx)], tag="act")[0]

    def observe(self, ev):
        self.events.append(ev); self.t = ev["t"]

    def predict(self, items, tag="eval"):
        raise NotImplementedError

    def snapshot(self):
        return {}

    # helpers for text methods
    def desc(self, obj):
        return P.obj_desc(obj, self.attrs_of(obj))

    def attrs_of(self, obj):
        return {k: self.table.get(k, obj) for k in self.schema.attrs if not k.startswith("tok_")}

    def _chunk_prompt(self, ch, memory):
        lines = "\n".join(f"{j + 1}. {P.obj_desc(o, self.attrs_of(o))} — {P.ctx_str(c)}" for j, (o, c) in enumerate(ch))
        return P.PREDICT.format(dests=", ".join(self.dests), memory=memory, items=lines, d0=self.dests[0], d1=self.dests[1])

    def _predict_chunk(self, ch, memory, tag, retry_only=False):
        """Fix 2026-12-21: with long histories the model sometimes analyses before answering and hit the old
        max_tokens (40n+50) before any JSON; the identical temperature-0 retry failed the same way and the whole chunk
        was scored '?'. Attempt 1 is unchanged (earlier successful answers stay identical); the retries add a
        JSON-only instruction and a larger budget (max prompt seen: ~25.4k tokens + 4096 < 32k context)."""
        prompt = self._chunk_prompt(ch, memory)
        attempts = [(prompt, 40 * len(ch) + 50), (prompt + P.JSON_ONLY, 2048), (prompt + P.JSON_ONLY, 4096)]
        for p, max_tokens in attempts[1:] if retry_only else attempts:
            out = self.llm(p, tag=tag, max_tokens=max_tokens, t=self.t)
            try:
                js = parse_json(out)
                return [str(js.get(str(j + 1), "?")).strip() for j in range(len(ch))]
            except Exception:
                continue
        return ["?"] * len(ch)

    def _predict_text(self, items, memory, tag):
        chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda ch: self._predict_chunk(ch, memory, tag), chunks))
        return [d for r in res for d in r]

    def memory(self):
        """The text memory the method shows the LLM at prediction time (used by predict and by rescoring)."""
        raise NotImplementedError


class ZeroShot(Method):
    name = "zeroshot"

    def memory(self):
        return P.MEM_NONE

    def predict(self, items, tag="eval"):
        return self._predict_text(items, self.memory(), tag)


class RawHistory(Method):
    """All evidence in the prompt. `budget_chars` = context budget for the history: only the most recent events that
    fit are kept (only binds in the 1000-turn runs)."""
    name = "raw"
    DEFAULT_BUDGET = 80000      # ~24k tokens: what fits next to the prompt in the 32k-token context of the server

    def __init__(self, *a, budget_chars=None, **k):
        super().__init__(*a, **k)
        self.budget = budget_chars or self.DEFAULT_BUDGET
        self.n_in_context = 0

    def memory(self):
        if not self.events:
            return P.MEM_NONE
        lines, n = [], 0
        for e in reversed(self.events):
            l = P.event_line(e, self.desc)
            if n + len(l) + 1 > self.budget:
                break
            lines.append(l); n += len(l) + 1
        self.n_in_context = len(lines)
        return P.MEM_RAW.format(history="\n".join(reversed(lines)))

    def predict(self, items, tag="eval"):
        return self._predict_text(items, self.memory(), tag)

    def snapshot(self):
        return {"n_in_context": self.n_in_context, "n_events": len(self.events)}


class Summary(Method):
    """Text memory: a summary the LLM rewrites after every event."""
    name = "summary"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.summary = "(empty)"
        self.history = []

    def observe(self, ev):
        super().observe(ev)
        out = self.llm(P.SUMMARY_UPDATE.format(dests=", ".join(self.dests), summary=self.summary,
                                               event=P.event_line(ev, self.desc)), tag="summary_update", max_tokens=2000, t=self.t)
        self.summary = out.strip() or self.summary

    def memory(self):
        return P.MEM_NONE if self.summary == "(empty)" else P.MEM_SUMMARY.format(summary=self.summary)

    def predict(self, items, tag="eval"):
        return self._predict_text(items, self.memory(), tag)

    def snapshot(self):
        return {"summary": self.summary}


# ----------------------------------------------------------------------------- shared DSL machinery
class Labeler:
    """LLM predicate invention: label every object once for a NL definition; cached as a table column."""

    def __init__(self, llm, objects):
        self.llm, self.objects = llm, list(objects)
        self.cache = {}

    def label(self, name, definition, t=None):
        key = definition.strip().lower()
        if key in self.cache:
            return self.cache[key]
        col = {}
        chunks = [self.objects[i:i + 70] for i in range(0, len(self.objects), 70)]

        def one(ch):
            out = self.llm(P.LABEL.format(name=name, definition=definition, objects=", ".join(ch)),
                           tag="label", max_tokens=12 * len(ch) + 50, t=t)
            try:
                js = parse_json(out)
            except Exception:
                js = {}
            return {o: bool(int(js.get(o, 0))) if str(js.get(o, 0)).strip() in ("0", "1") else bool(js.get(o, False)) for o in ch}

        with ThreadPoolExecutor(4) as ex:
            for part in ex.map(one, chunks):
                col.update(part)
        self.cache[key] = col
        return col


def evidence_table(events):
    rows = {}
    for e in events:
        if e["type"] == "observation":
            k = (e["obj"], P.ctx_str(e["ctx"]), f"user put it in {e['dest']}")
        elif e["type"] == "accept":
            k = (e["obj"], P.ctx_str(e["ctx"]), f"agent put it in {e['dest']}, accepted")
        else:
            k = (e["obj"], P.ctx_str(e["ctx"]), f"agent put it in {e['agent_pred']}, CORRECTED to {e['dest']}")
        rows[k] = rows.get(k, 0) + 1
    if not rows:
        return "(no evidence yet)"
    return "\n".join(f"{o} | {c} | {w}" + (f" x{n}" if n > 1 else "") for (o, c, w), n in rows.items())


def expand_or(text):
    """No-invention ablation only: without `define` the model has no way to name a disjunction, so it writes
    `if A or B -> d`. Rewrite pure disjunctions (optionally inside parentheses, optionally AND-ed with one
    conjunction prefix) into one rule per alternative, which is exactly equivalent in a first-match list."""
    out = []
    for line in text.split("\n"):
        m = re.match(r"^(\s*)if\s+(.*?)\s*->\s*(\S+)\s*$", line)
        if not m or " or " not in m.group(2):
            out.append(line); continue
        ind, cond, dest = m.groups()
        pm = re.match(r"^(.*?)\(\s*(.*?)\s*\)\s*$", cond)
        prefix, alts = (pm.group(1), pm.group(2)) if pm else ("", cond)
        prefix = prefix.strip()
        if prefix and not prefix.endswith(" and"):
            out.append(line); continue
        for a in alts.split(" or "):
            a = a.strip().strip("()")
            out.append(f"{ind}if {prefix + ' ' if prefix else ''}{a} -> {dest}")
    return "\n".join(out)


class DSLWorker:
    """Proposal / compile / predicate-invention logic shared by LLMProgram and HabitsAsCode."""

    def __init__(self, method):
        self.m = method
        self.labeler = Labeler(method.llm, [o["name"] for o in method.world["objects"]])
        self.defs = {}           # invented predicate name -> definition (already labelled into table)
        self.stats = {"proposed": 0, "parsed": 0, "valid": 0, "fixed": 0, "invented": 0}
        self.allow_define = getattr(method, "allow_define", True)   # False = no predicate invention at all

    def attr_desc(self):
        out = []
        for k, typ in self.m.schema.attrs.items():
            if k.startswith("tok_"):
                continue
            out.append(f"{k} (bool)" if typ == "bool" else f"{k} (one of: {', '.join(typ)})")
        for k, d in self.defs.items():
            out.append(f'{k} (bool, invented: "{d}")')
        out.append("tok_<word> (bool: object name contains <word>, for words shared by several names, e.g. tok_food, tok_clothes)")
        return "; ".join(out) if out else "(none — only object names; invent properties with define)"

    def dsl_spec(self):
        spec = P.DSL_SPEC.format(attrs=self.attr_desc(), dests=", ".join(self.m.dests),
                                 objects=", ".join(o["name"] for o in self.m.world["objects"]))
        if not self.allow_define:
            spec = P.strip_define(spec)
        return spec

    def add_predicate(self, name, definition, t=None):
        name = re.sub(r"\W", "_", name.strip().lower())[:40] or "pred"
        if name in self.defs and self.defs[name].strip().lower() == definition.strip().lower():
            return name
        base, i = name, 2
        while name in self.m.schema.attrs or name in self.defs or name in ("obj", "ctx", "not", "and", "if", "default"):
            name = f"{base}_{i}"; i += 1
        col = self.labeler.label(name, definition, t=t)
        self.m.table.add(name, col)
        self.m.schema.attrs[name] = "bool"
        self.defs[name] = definition
        self.stats["invented"] += 1
        return name

    def compile(self, text, t=None, allow_fix=True):
        """Parse + register invented predicates + typecheck. Returns Program or None."""
        self.stats["proposed"] += 1
        err = None
        for attempt in range(2 if allow_fix else 1):
            try:
                if not self.allow_define:
                    text = expand_or(text)
                prog = dsl.parse(text)
                self.stats["parsed"] += 1
                if prog.defs and not self.allow_define:
                    raise dsl.DSLError("`define` is not available; use only the listed attributes")
                rename = {}
                for k, d in prog.defs.items():
                    if k in self.m.schema.attrs and k not in self.defs:
                        raise dsl.DSLError(f"`define {k}` clashes with an existing attribute; choose another name")
                    rename[k] = self.add_predicate(k, d, t=t)
                if any(a != b for a, b in rename.items()):
                    prog.rules = [dsl.Rule(tuple(dsl.Lit(l.kind, rename.get(l.name, l.name), l.op, l.value, l.neg)
                                                 if l.kind == "attr" else l for l in r.lits), r.dest) for r in prog.rules]
                prog.defs = {rename[k]: d for k, d in prog.defs.items()}
                # carry definitions of previously invented predicates the program uses
                for r in prog.rules:
                    for l in r.lits:
                        if l.kind == "attr" and l.name in self.defs:
                            prog.defs.setdefault(l.name, self.defs[l.name])
                dsl.typecheck(prog, self.m.schema)
                self.stats["valid"] += 1
                if attempt:
                    self.stats["fixed"] += 1
                return prog
            except dsl.DSLError as e:
                err = str(e)
                if not allow_fix or attempt == 1:
                    return None
                fix = P.FIX_DSL.format(error=err, program=text) + "\n\n" + self.dsl_spec()
                if not self.allow_define:
                    fix = P.strip_define(fix)
                out = self.m.llm(fix,
                                 tag="fix", max_tokens=1500, t=t)
                blocks = re.findall(r"```(?:dsl)?\s*\n(.*?)```", out, re.S)
                text = blocks[0] if blocks else out
        return None

    def propose(self, events, n, t=None, temperature=None):
        prompt = P.PROPOSE.format(dests=", ".join(self.m.dests), dsl=self.dsl_spec(), evidence=evidence_table(events), n=n)
        if not self.allow_define:
            prompt = P.strip_define(prompt)
        out = self.m.llm(prompt, tag="propose", max_tokens=1200 * n, t=t, temperature=temperature)
        blocks = re.findall(r"```(?:dsl)?\s*\n(.*?)```", out, re.S)
        progs = []
        for b in blocks[:n]:
            p = self.compile(b, t=t)
            if p is not None:
                progs.append(p)
        return progs


class LLMProgram(Method):
    """User-as-Code style: the LLM writes the rule program directly from the history; no execution-based
    verification, no posterior. Re-written at bootstrap and whenever a correction contradicts it."""
    name = "llmprog"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.w = DSLWorker(self)
        self.prog = None
        self.n_writes = 0

    def _write(self):
        progs = self.w.propose(self.events, 1, t=self.t)
        self.n_writes += 1
        if progs:
            self.prog = progs[0]
        elif self.prog is None:
            self.prog = dsl.Program([], self.dests[0])

    def act(self, obj, ctx):
        if self.prog is None:
            self._write()
        return dsl.run(self.prog, obj, ctx, self.table)

    def observe(self, ev):
        super().observe(ev)
        if ev["type"] == "correction":
            self._write()

    def predict(self, items, tag="eval"):
        if self.prog is None:
            self._write()
        return [dsl.run(self.prog, o, c, self.table) for o, c in items]

    def snapshot(self):
        return {"program": self.prog.text() if self.prog else None, "dsl_stats": dict(self.w.stats),
                "n_writes": self.n_writes}


# ----------------------------------------------------------------------------- symbolic
CTX_OPTS = [(), (dsl.Lit("ctx", "guests"),), (dsl.Lit("ctx", "guests", neg=True),),
            (dsl.Lit("ctx", "toddler"),), (dsl.Lit("ctx", "toddler", neg=True),)]


def literal_pool(schema, pairs=True):
    """Object-level literals from the schema (+ optional conjunctions of two positive literals)."""
    lits = []
    for k, typ in schema.attrs.items():
        if typ == "bool":
            lits += [dsl.Lit("attr", k), dsl.Lit("attr", k, neg=True)]
        else:
            lits += [dsl.Lit("attr", k, "==", v) for v in typ]
    conds = [(l,) for l in lits]
    if pairs:
        pos = [l for l in lits if not l.neg and not l.name.startswith("tok_")]
        conds += [(a, b) for i, a in enumerate(pos) for b in pos[i + 1:] if not (a.name == b.name)]
    return conds


class Rivest(Method):
    """Symbolic-only decision list (Rivest 1987), greedy with Laplace accuracy for noise tolerance.
    Refit on all evidence after every event. No LLM."""
    name = "rivest"
    uses_llm = False

    def __init__(self, *a, min_cov=2, max_rules=40, **k):
        super().__init__(*a, **k)
        self.min_cov, self.max_rules = min_cov, max_rules
        self.prog = dsl.Program([], self.dests[0])
        self.base_conds = literal_pool(self.schema)

    def fit(self):
        items = [(e["obj"], e["ctx"]) for e in self.events]
        y = np.array([self.didx[e["dest"]] for e in self.events])
        if not len(y):
            return
        K = len(self.dests)
        b = dsl.Batch(items, self.table)
        conds = [c + x for c in self.base_conds for x in CTX_OPTS] + list(CTX_OPTS[1:])
        conds += [(dsl.Lit("obj", "obj", "==", o),) for o in sorted(set(o for o, _ in items))]
        M = np.stack([b.cond(c) for c in conds])                       # C x n
        Y = np.eye(K)[y]                                                # n x K
        alive = np.ones(len(y), bool)
        rules = []
        while alive.any() and len(rules) < self.max_rules:
            ys = y[alive]
            maj = np.bincount(ys, minlength=K).argmax()
            if (ys == maj).all():
                break
            cnt = (M & alive) @ Y                                       # C x K
            cov = cnt.sum(1, keepdims=True)
            lap = (cnt + 1) / (cov + K)
            lap[cov[:, 0] < self.min_cov] = -1
            ci, d = np.unravel_index(lap.argmax(), lap.shape)
            default_lap = ((ys == maj).sum() + 1) / (len(ys) + K)
            if lap[ci, d] <= default_lap:
                break
            rules.append(dsl.Rule(conds[ci], self.dests[d]))
            alive &= ~M[ci]
        ys = y[alive] if alive.any() else y
        self.prog = dsl.Program(rules, self.dests[np.bincount(ys, minlength=K).argmax()])

    def observe(self, ev):
        super().observe(ev)
        self.fit()

    def act(self, obj, ctx):
        return dsl.run(self.prog, obj, ctx, self.table)

    def predict(self, items, tag="eval"):
        return [dsl.run(self.prog, o, c, self.table) for o, c in items]

    def snapshot(self):
        return {"program": self.prog.text()}
