"""Simulated user driven by a ground-truth program p*.

Each turn produces one evidence event:
  * observation (prob p_obs): the user places object x in context c. With prob `oneoff` the placement is a
    one-off action: the object is dropped on a casual surface that is not p*(x,c).
  * agent task (prob 1-p_obs): the agent places x; if wrong the user corrects it with p*(x,c) ('correction'),
    else the placement is accepted ('accept'). Corrections are noise-free.
`rule_control=(i, f)` makes GT rule i fire on a fraction f of turns (rare-rule experiment).
"""
import itertools, random
from . import dsl

CASUAL = ["living_room_shelf", "desk", "entry_table", "kitchen_drawer", "bookshelf"]
CTXS = [dict(guests=g, toddler=d) for g, d in itertools.product([False, True], [False, True])]


def ctx_key(c):
    return (bool(c["guests"]), bool(c["toddler"]))


def first_match(prog, obj, ctx, table):
    for i, r in enumerate(prog.rules):
        if all(dsl.eval_lit(l, obj, ctx, table) for l in r.lits):
            return i
    return -1


class SimUser:
    def __init__(self, prog, world, table, seed, oneoff=0.10, p_obs=0.7, p_guests=0.3, p_toddler=0.3,
                 rule_control=None):
        self.prog, self.table, self.rng = prog, table, random.Random(seed)
        self.seen = list(world["split"]["seen"])
        self.oneoff, self.p_obs, self.pg, self.pt = oneoff, p_obs, p_guests, p_toddler
        self.rule_control = rule_control
        if rule_control:
            i, _ = rule_control
            self.fire = [(o, c) for o in self.seen for c in CTXS if first_match(prog, o, c, table) == i]
            assert self.fire, f"rule {i} never fires on seen objects"
        self.t = 0

    def truth(self, obj, ctx):
        return dsl.run(self.prog, obj, ctx, self.table)

    def _sample(self):
        rng = self.rng
        if self.rule_control:
            i, f = self.rule_control
            if rng.random() < f:
                o, c = rng.choice(self.fire)
                return o, dict(c)
            while True:
                o, c = self._natural()
                if first_match(self.prog, o, c, self.table) != i:
                    return o, c
        return self._natural()

    def _natural(self):
        c = dict(guests=self.rng.random() < self.pg, toddler=self.rng.random() < self.pt)
        return self.rng.choice(self.seen), c

    def step(self, agent_act):
        """agent_act(obj, ctx) -> dest. Returns the evidence event dict."""
        self.t += 1
        obj, ctx = self._sample()
        truth = self.truth(obj, ctx)
        ev = {"t": self.t, "obj": obj, "ctx": ctx, "truth": truth, "fired_rule": first_match(self.prog, obj, ctx, self.table)}
        if self.rng.random() < self.p_obs:
            ev["type"] = "observation"
            if self.rng.random() < self.oneoff:
                ev["dest"] = self.rng.choice([d for d in CASUAL if d != truth])
                ev["oneoff"] = True
            else:
                ev["dest"], ev["oneoff"] = truth, False
        else:
            pred = agent_act(obj, ctx)
            ev["agent_pred"] = pred
            ev["type"] = "accept" if pred == truth else "correction"
            ev["dest"], ev["oneoff"] = truth, False
        return ev
