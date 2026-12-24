"""Zero-shot answering, the tool-augmented workflow and the controls."""
from . import prompts as P
from .tasks import Tools

MAX_CALLS = 6                                            # per round
CONDITIONS = {"tools": "tool-augmented workflow of the paper",
              "fixed_type": "fixed question type: no routing step",
              "placebo": "placebo knowledge: same procedure, knowledge that does not belong to the case",
              "self_listed": "self-listed patterns: no lookup (TCM-SD)",
              "self_review": "self-review, no tools",
              "one_sentence": "one-sentence instruction, no tools (obesity)"}


def ask(model, prompts):
    return [r["content"] for r in model.chat([[{"role": "user", "content": p}] for p in prompts])]


def near_name(name, names):
    """A misspelt tool name (at most two edits) is taken as the closest tool if that tool is unique."""
    if name in names or not name:
        return name

    def distance(a, b):
        row = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            prev, row[0] = row[0], i
            for j, cb in enumerate(b, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
        return row[-1]

    d = sorted((distance(name, m), m) for m in names)
    return d[0][1] if d[0][0] <= 2 and (len(d) == 1 or d[1][0] > d[0][0]) else name


def with_tools(model, task, zero_shot, routing=True):
    """Stage 1: the model calls tools. Stage 2: it answers with the tool outputs in a new conversation."""
    initial = [task.chosen(a) for a in zero_shot]
    tools = Tools(task, initial, routing)
    schemas, system = tools.schemas(), P.SYSTEM_TOOLS if routing else P.SYSTEM_FIXED_TYPE
    convs = [[{"role": "system", "content": system},
              {"role": "user", "content": q + "\n\n" + P.INITIAL_NOTE.format(init="、".join(x) or "（没有选出任何一项）") + "\n" + P.GATHER}]
             for q, x in zip(task.questions, initial)]
    state = [{"calls": [], "materials": []} for _ in convs]
    active = list(range(len(convs)))
    for _ in range(4 if routing else 3):
        nxt = []
        for i, r in zip(active, model.chat([convs[i] for i in active], tools=schemas, salvage=True) if active else []):
            calls = [(near_name(n, tools.names), a) for n, a in r["tool_calls"][:MAX_CALLS]]
            if not calls:
                continue
            results = [None] * len(calls)
            for k in sorted(range(len(calls)), key=lambda k: calls[k][0] != "tixing_panduan"):       # the routing step runs first
                results[k] = tools.execute(i, *calls[k])
            state[i]["calls"] += [{"name": n, "args": a} for n, a in calls]
            state[i]["materials"] += [f"〔{n}〕\n{t}" for (n, _), t in zip(calls, results) if n != "tixing_panduan" and not t.startswith(P.NO_INFORMATION + ("没有名为",))]
            model.add_tools(convs[i], r, calls, results)
            nxt.append(i)
        active = nxt
    todo = [i for i, s in enumerate(state) if s["materials"]]                   # without knowledge, the zero-shot answer is kept
    got = dict(zip(todo, ask(model, [task.questions[i] + P.REFER.format(materials="\n\n".join(dict.fromkeys(state[i]["materials"]))) for i in todo])))
    return [{"final": got.get(i, zero_shot[i]), "calls": s["calls"]} for i, s in enumerate(state)]


def answer_with_own_list(model, task, first, refer, limit):
    """The model first writes the disease and its usual patterns from its own knowledge, then answers with them."""
    outs = model.chat([[{"role": "system", "content": P.ROLE}, {"role": "user", "content": q + "\n\n" + first}] for q in task.questions])
    own = [r["content"].strip()[:limit] for r in outs]
    return ask(model, [q + (refer.format(names=n) if n else "") for q, n in zip(task.questions, own)])


def run(model, task, condition, zero_shot):
    """Runs one condition; zero_shot holds the zero-shot answers of the same model and seed."""
    if condition in ("tools", "placebo", "fixed_type"):
        return with_tools(model, task, zero_shot, routing=condition != "fixed_type")
    if condition == "self_listed":
        finals = answer_with_own_list(model, task, P.SELF_LISTED_ASK, P.SELF_LISTED_REFER, 400)
    elif condition == "self_review":
        finals = ask(model, [q + P.SELF_REVIEW.format(init="、".join(task.chosen(a)) or "（没有选出任何一项）") for q, a in zip(task.questions, zero_shot)])
    elif condition == "one_sentence":
        finals = ask(model, [q + P.ONE_SENTENCE for q in task.questions])
    else:
        raise ValueError(condition)
    return [{"final": a} for a in finals]
