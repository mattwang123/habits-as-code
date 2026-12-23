"""The program language for user habits: an ordered decision list (first matching rule wins, default ends the list).

Grammar (frozen v1.0, see docs/SCHEMA.md):
    program  := (define | rule)* default
    define   := 'define' NAME ':' '"' natural-language definition '"'      # invented object predicate (bool)
    rule     := 'if' cond '->' DEST
    default  := 'default' '->' DEST
    cond     := lit ('and' lit)*
    lit      := ['not'] NAME                      # boolean object attribute (basic, oracle or invented)
              | NAME ('=='|'!=') VALUE            # categorical object attribute
              | ['not'] 'ctx.' CTXVAR             # context variable (guests, toddler)
              | 'obj' '==' OBJNAME                # single-object exception atom (higher prior cost)
"""
import re
from dataclasses import dataclass, field
import numpy as np

OBJ_COST = 3.0   # prior cost of a single-object exception atom
LIT_COST = 1.0
RULE_COST = 1.0
DEFINE_COST = 1.0


class DSLError(Exception):
    pass


@dataclass(frozen=True)
class Lit:
    kind: str          # 'attr' | 'ctx' | 'obj'
    name: str          # attribute / ctx var / object name
    op: str = "is"     # 'is' (bool), '==' / '!=' (categorical)
    value: object = True  # bool for 'is'/'ctx'; str for categorical; obj name for 'obj'
    neg: bool = False

    def text(self):
        if self.kind == "obj":
            return f"obj == {self.value}"
        if self.kind == "ctx":
            return ("not " if self.neg else "") + f"ctx.{self.name}"
        if self.op == "is":
            return ("not " if self.neg else "") + self.name
        return f"{self.name} {self.op} {self.value}"

    def cost(self):
        return OBJ_COST if self.kind == "obj" else LIT_COST


@dataclass
class Rule:
    lits: tuple
    dest: str

    def text(self):
        return "if " + " and ".join(l.text() for l in self.lits) + f" -> {self.dest}"

    def is_exception(self):
        return any(l.kind == "obj" for l in self.lits)


@dataclass
class Program:
    rules: list
    default: str
    defs: dict = field(default_factory=dict)   # invented predicate name -> NL definition

    def text(self):
        out = [f'define {k}: "{v}"' for k, v in self.defs.items() if self.uses(k)]
        out += [r.text() for r in self.rules]
        out.append(f"default -> {self.default}")
        return "\n".join(out)

    def uses(self, attr):
        return any(l.kind == "attr" and l.name == attr for r in self.rules for l in r.lits)

    def size(self):
        s = RULE_COST  # default
        for r in self.rules:
            s += RULE_COST + sum(l.cost() for l in r.lits)
        s += DEFINE_COST * sum(1 for k in self.defs if self.uses(k))
        return s

    def key(self):
        return "\n".join([r.text() for r in self.rules] + [self.default])

    def copy(self):
        return Program(list(self.rules), self.default, dict(self.defs))


# ----------------------------------------------------------------------------- parsing
_LINE_RE = re.compile(r"^\s*(?:[-*\d.)]+\s*)?(.*?)\s*$")


def _norm(tok):
    return tok.strip().strip("`'\"").strip()


def parse_lit(s):
    s = _norm(s)
    neg = False
    m = re.match(r"^(not\s+|!\s*)(.*)$", s, re.I)
    if m:
        neg, s = True, _norm(m.group(2))
    m = re.match(r"^obj(?:ect)?(?:\.name)?\s*==\s*(.+)$", s, re.I)
    if m:
        if neg:
            raise DSLError(f"negated obj atom not allowed: {s}")
        return Lit("obj", "obj", "==", _norm(m.group(1)))
    m = re.match(r"^ctx\.(\w+)(?:\s*==\s*(true|false))?$", s, re.I)
    if m:
        if m.group(2) and m.group(2).lower() == "false":
            neg = not neg
        return Lit("ctx", m.group(1).lower(), "is", True, neg)
    m = re.match(r"^([\w\-]+)\s*(==|!=)\s*(.+)$", s)
    if m:
        name, op, val = m.group(1), m.group(2), _norm(m.group(3))
        if val.lower() in ("true", "false"):
            isneg = (val.lower() == "false") != (op == "!=")
            return Lit("attr", name, "is", True, neg ^ isneg)
        if neg:
            op = "!=" if op == "==" else "=="
        return Lit("attr", name, op, val)
    m = re.match(r"^([\w\-]+)$", s)
    if m:
        return Lit("attr", m.group(1), "is", True, neg)
    raise DSLError(f"cannot parse literal: {s!r}")


def parse(text):
    """Parse DSL text into a Program (no type checking). Tolerates bullets/backticks/code fences."""
    rules, default, defs = [], None, {}
    for raw in text.splitlines():
        line = _LINE_RE.match(raw).group(1)
        line = line.strip("`").strip()
        if not line or line.startswith("#") or line.startswith("```"):
            continue
        m = re.match(r'^define\s+([\w\-]+)\s*:\s*"?(.*?)"?\s*$', line, re.I)
        if m:
            defs[m.group(1)] = m.group(2).strip()
            continue
        m = re.match(r"^(?:else\s+|otherwise\s*,?\s*)?default\s*(?:->|:|=>)\s*(\S+)\s*$", line, re.I)
        if m:
            default = _norm(m.group(1)); continue
        m = re.match(r"^(?:else\s+)?if\s+(.+?)\s*(?:->|=>|then)\s*(\S+)\s*$", line, re.I)
        if m:
            cond, dest = m.group(1), _norm(m.group(2))
            lits = tuple(parse_lit(x) for x in re.split(r"\s+and\s+|\s*&&\s*", cond, flags=re.I))
            rules.append(Rule(lits, dest)); continue
        raise DSLError(f"cannot parse line: {raw!r}")
    if default is None:
        raise DSLError("missing default")
    return Program(rules, default, defs)


# ----------------------------------------------------------------------------- type checking
class Schema:
    """attrs: name -> 'bool' | list of categorical values. objects: set of names. dests: list."""

    def __init__(self, attrs, objects, dests, ctx_vars=("guests", "toddler")):
        self.attrs, self.objects, self.dests, self.ctx_vars = dict(attrs), set(objects), list(dests), list(ctx_vars)

    def with_attr(self, name, typ="bool"):
        s = Schema(self.attrs, self.objects, self.dests, self.ctx_vars)
        s.attrs[name] = typ
        return s


def typecheck(prog, schema):
    """Raise DSLError on the first type error. Invented predicates (prog.defs) count as bool attrs."""
    for r in prog.rules + [Rule((), prog.default)]:
        if r.dest not in schema.dests:
            raise DSLError(f"unknown destination {r.dest!r}")
        for l in r.lits:
            if l.kind == "obj":
                if l.value not in schema.objects:
                    raise DSLError(f"unknown object {l.value!r}")
            elif l.kind == "ctx":
                if l.name not in schema.ctx_vars:
                    raise DSLError(f"unknown context variable ctx.{l.name}")
            else:
                typ = schema.attrs.get(l.name, "bool" if l.name in prog.defs else None)
                if typ is None:
                    raise DSLError(f"unknown attribute {l.name!r}")
                if l.op == "is" and typ != "bool":
                    raise DSLError(f"attribute {l.name!r} is categorical; use == / !=")
                if l.op != "is":
                    if typ == "bool":
                        raise DSLError(f"attribute {l.name!r} is boolean; use `{l.name}` or `not {l.name}`")
                    if l.value not in typ:
                        raise DSLError(f"value {l.value!r} not in domain of {l.name}: {typ}")
    return True


# ----------------------------------------------------------------------------- interpretation
class AttrTable:
    """Deterministic attribute lookup: table[attr][obj] -> value. Invented predicates are cached columns."""

    def __init__(self, cols):
        self.cols = {k: dict(v) for k, v in cols.items()}

    def get(self, attr, obj):
        return self.cols[attr][obj]

    def add(self, attr, col):
        self.cols[attr] = dict(col)


def eval_lit(l, obj, ctx, table):
    if l.kind == "obj":
        return obj == l.value
    if l.kind == "ctx":
        return bool(ctx[l.name]) != l.neg
    v = table.get(l.name, obj)
    if l.op == "is":
        return bool(v) != l.neg
    return (v == l.value) if l.op == "==" else (v != l.value)


def run(prog, obj, ctx, table):
    """Execute the program on one (object, context). Deterministic."""
    for r in prog.rules:
        if all(eval_lit(l, obj, ctx, table) for l in r.lits):
            return r.dest
    return prog.default


class Batch:
    """Vectorised execution over a fixed list of (obj, ctx) items; caches literal truth vectors."""

    def __init__(self, items, table):
        self.items, self.table, self.n = items, table, len(items)
        self._cache = {}

    def lit(self, l):
        k = (l.kind, l.name, l.op, l.value, l.neg)
        v = self._cache.get(k)
        if v is None:
            v = np.fromiter((eval_lit(l, o, c, self.table) for o, c in self.items), bool, self.n)
            self._cache[k] = v
        return v

    def cond(self, lits):
        m = np.ones(self.n, bool)
        for l in lits:
            m &= self.lit(l)
        return m

    def run(self, prog, dest_index):
        """Return int array of destination indices."""
        out = np.full(self.n, dest_index[prog.default], np.int16)
        free = np.ones(self.n, bool)
        for r in prog.rules:
            hit = free & self.cond(r.lits)
            out[hit] = dest_index[r.dest]
            free &= ~hit
        return out

    def extend(self, items):
        """Append items (keeps cache valid by recomputing lazily)."""
        items = list(items)
        for k, v in list(self._cache.items()):
            l = Lit(k[0], k[1], k[2], k[3], k[4])
            add = np.fromiter((eval_lit(l, o, c, self.table) for o, c in items), bool, len(items))
            self._cache[k] = np.concatenate([v, add])
        self.items = list(self.items) + items
        self.n = len(self.items)

    def invalidate(self, attr):
        for k in [k for k in self._cache if k[0] == "attr" and k[1] == attr]:
            del self._cache[k]
