"""Task loading: world, attribute tables per condition, T1 personas, T2 programs."""
import json, os
from . import dsl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def load_world():
    return json.load(open(os.path.join(DATA, "world.json")))


def oracle_table(world):
    cols = {}
    for o in world["objects"]:
        for k, v in {**o["basic"], **o["tokens"], **o["oracle"]}.items():
            cols.setdefault(k, {})[o["name"]] = v
    return dsl.AttrTable(cols)


def schema_for(world, condition):
    """condition: 'oracle' = basic + name tokens + oracle attrs; 'basic' = VirtualHome physical props + name tokens;
    'names' = name tokens only (object names only)."""
    assert condition in ("names", "basic", "oracle")
    attrs = dict(world["attributes"]["tokens"])
    if condition in ("basic", "oracle"):
        attrs.update(world["attributes"]["basic"])
    if condition == "oracle":
        attrs.update(world["attributes"]["oracle"])
    return dsl.Schema(attrs, [o["name"] for o in world["objects"]], world["destinations"], world["context_vars"])


def table_for(world, condition):
    full = oracle_table(world)
    keep = schema_for(world, condition).attrs
    return dsl.AttrTable({k: v for k, v in full.cols.items() if k in keep})


def load_task(task_id):
    """task_id like 't1/p0' or 't2/g07'. Returns dict with program (Program) etc."""
    suite, tid = task_id.split("/")
    d = json.load(open(os.path.join(DATA, suite, "tasks", tid + ".json")))
    d["prog"] = dsl.parse(d["program"])
    return d


def list_tasks(suite, split=None):
    ds = sorted(f[:-5] for f in os.listdir(os.path.join(DATA, suite, "tasks")) if f.endswith(".json"))
    out = []
    for t in ds:
        d = json.load(open(os.path.join(DATA, suite, "tasks", t + ".json")))
        if split is None or d["split"] == split:
            out.append(f"{suite}/{t}")
    return out
