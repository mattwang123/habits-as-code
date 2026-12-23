"""Fixed prompts (one per method role). Saved verbatim in every LLM log."""


def yn(b):
    return "yes" if b else "no"


def ctx_str(c):
    return f"guests={yn(c['guests'])}, toddler={yn(c['toddler'])}"


def event_line(ev, desc=None):
    """desc: optional function obj -> 'name [attrs]' so text methods see the same starting attributes."""
    head = f"t={ev['t']} | {desc(ev['obj']) if desc else ev['obj']} | {ctx_str(ev['ctx'])} | "
    if ev["type"] == "observation":
        return head + f"user put it in {ev['dest']}"
    if ev["type"] == "accept":
        return head + f"agent put it in {ev['agent_pred']}; user accepted"
    return head + f"agent put it in {ev['agent_pred']}; user CORRECTED it to {ev['dest']}"


def obj_desc(name, attrs):
    """attrs: dict of starting attributes for this object (bool or categorical)."""
    parts = [k if v is True else f"{k}={v}" for k, v in attrs.items() if v not in (False, None)]
    return f"{name} [{', '.join(parts)}]" if parts else name


TASK_INTRO = ("You are a household robot that tidies up for one specific user. Each object must be put in one of these "
              "destinations: {dests}.\nThe context of each tidying moment has two flags: guests (visitors are in the "
              "house) and toddler (a small child is in the house).\n")

PREDICT = TASK_INTRO + """{memory}
Decide where THIS user would put each of the following objects in the given context.
{items}

Answer with a JSON object mapping item number to destination, e.g. {{"1": "{d0}", "2": "{d1}"}}. Use only the destination names listed above. Output only the JSON."""

JSON_ONLY = ("\n\nIMPORTANT: reply with the JSON object only. Do not write any analysis or explanation; "
             "the first character of your reply must be {")

MEM_NONE ="You know nothing about this user yet; use common sense."
MEM_RAW = "Here is everything you have observed so far about this user, in time order (observations of the user tidying, and your own placements that the user accepted or corrected):\n{history}"
MEM_SUMMARY = "Here is your memory of this user's tidying preferences:\n{summary}"

SUMMARY_UPDATE = TASK_INTRO + """You keep a written memory of this user's tidying preferences. It is the only thing you will remember about the user; you will use it later to decide where to put objects, including objects you have never seen.

Current memory:
{summary}

New event:
{event}

Rewrite the memory so that it incorporates the new event. Keep general rules where they are justified by what you have seen, and keep the memory concise. Output only the new memory."""

DSL_SPEC = """The user model is a program in this DSL (an ordered decision list; the FIRST matching rule wins):
    define <name>: "<definition>"      # optional: invent a new yes/no property of objects, defined in plain English;
                                       # it will be labelled for every object automatically
    if <cond> -> <destination>
    ...
    default -> <destination>
<cond> is one or more literals joined by "and". Literals:
    <bool_attr>   |  not <bool_attr>
    <cat_attr> == <value>  |  <cat_attr> != <value>
    ctx.guests  |  not ctx.guests  |  ctx.toddler  |  not ctx.toddler
    obj == <object_name>               # single-object exception; use only when one object breaks a pattern
Available attributes: {attrs}
Destinations: {dests}
Object names: {objects}
"""

PROPOSE = TASK_INTRO + """{dsl}
Evidence about this user so far (object | context | what happened; "xN" = seen N times):
{evidence}

Notes: the user's own passive placements are noisy (sometimes an object is just dropped somewhere once). Your own placements that the user accepted or corrected are reliable.

Write {n} different candidate programs that explain this user's habits and would generalise to objects not seen yet. Prefer general rules (invent a predicate with `define` when the existing attributes cannot express a pattern) over listing single objects. For each candidate, give one line "Hypothesis: ..." and then the program in a ```dsl code block. Output nothing else."""

REPAIR_PREDICATES = TASK_INTRO + """{dsl}
Current best program:
```dsl
{program}
```
It mispredicts these pieces of evidence (object | context | observed destination | program's destination | evidence type):
{counterexamples}

Propose up to {k} NEW yes/no properties of objects that would help a program separate these objects from the others (for example "things a guest would find embarrassing", "sharp or toxic things a child could hurt itself with"). Do not write rules. Answer as JSON: {{"predicates": [{{"name": "snake_case_name", "definition": "..."}}]}}"""

LABEL = """Property: {name} — "{definition}"
For each household object below, answer 1 if it typically has this property and 0 otherwise.
Objects: {objects}
Answer with a JSON object mapping every object name to 0 or 1. Output only the JSON."""

FIX_DSL = """Your program has an error: {error}
Rewrite this program so that it is valid in the DSL (use only the listed attributes, values, destinations and object names, or `define` new properties). Output only the corrected program in a ```dsl code block.
```dsl
{program}
```"""

T2_FILTER = """Here is a set of household tidying habits written as an ordered rule list (first matching rule wins). Attributes: category, hazardous (dangerous for a small child), fragile, valuable, private (embarrassing if guests see it), perishable, frequent_use, kids_item. ctx.guests = visitors present; ctx.toddler = small child present.

{program}

Could a real person plausibly hold this whole set of habits? Rate commonsense plausibility from 1 (absurd, e.g. food kept in the garage, socks in the fridge) to 5 (entirely natural). A habit can be idiosyncratic and still plausible. Answer as JSON: {{"reason": "...", "score": <1-5>}}"""


def strip_define(text):
    """No-invention ablation. The DSL text is kept IDENTICAL (removing lines changed the model's output format and
    broke parsing); instead `define` is explicitly disabled. compile() rejects any program that still uses it."""
    note = ("\nIMPORTANT: in this setting `define` is DISABLED — do not invent new properties; use only the listed "
            "attributes, ctx flags and obj == <name> exceptions. There is no `or` and no parentheses: to cover alternatives, "
            "write several rules with the same destination.\n")
    if "DISABLED" in text:
        return text
    text = text.replace(" (invent a predicate with `define` when the existing attributes cannot express a pattern)", "")
    text = text.replace(", or `define` new properties", "")
    return text.replace("Available attributes:", note.strip() + "\nAvailable attributes:", 1) if "Available attributes:" in text else text + note
