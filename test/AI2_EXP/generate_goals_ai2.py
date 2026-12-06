# generate_goals_ai2.py v5 —— 场景感知论域 + 兼容表预筛 + 退化目标过滤
# 运行: xvfb-run -a python generate_goals_ai2.py [场景号...]   (默认 1)
# 产出: ai2_{level}_test_100_FloorPlan{N}.txt
import sys, json, random
import btgym

SCENES = ["FloorPlan" + s for s in (sys.argv[1:] or ["1"])]
SURVEY = json.load(open("scene_domains.json"))

print("Creating env (只取论域，读完即关)...")
env = btgym.make("AI-PutAppleInFridge")
from btgym.envs.AI2Thor.exec_lib._base.ATAction import ATAction as A
GLOB = {k: set(getattr(A, k)) for k in
        ("PICKUPABLE", "OPENABLE", "TOGGLEABLE", "RECEPTACLES", "SURFACES", "ALL_OBJECTS")}
env.close()

COMPAT = SURVEY["compatibility"]
def scene_dom(sc):
    d = SURVEY["scenes"][sc]
    lower = {"PICKUPABLE": "pickupable", "OPENABLE": "openable",
             "TOGGLEABLE": "toggleable", "RECEPTACLES": "receptacle",
             "SURFACES": "receptacle"}
    dom = {k: sorted(GLOB[k] & {x.lower() for x in d[lower[k]]}) for k in lower}
    uni = {x.lower() for k in ("pickupable", "receptacle", "openable", "toggleable")
           for x in d[k]}
    dom["ALL_OBJECTS"] = sorted(GLOB["ALL_OBJECTS"] & uni)
    return dom

_CI = {i.lower(): {r.lower(): v for r, v in d.items()} for i, d in COMPAT.items()}
def incompatible(item, box):
    return _CI.get(item.lower(), {}).get(box.lower()) == "incompatible_type"

def g(dom, key):
    return random.choice(dom[key])

def goal_of(dom, cond, st):
    if cond == "IsOn":
        item, surf = g(dom, "PICKUPABLE"), g(dom, "SURFACES")
        if item == surf or incompatible(item, surf):
            return None
        return "IsOn_" + item + "_" + surf
    if cond == "IsIn":
        item, box = g(dom, "PICKUPABLE"), g(dom, "RECEPTACLES")
        if item == box or incompatible(item, box):
            return None
        extra = " & IsClose_" + box if box in dom["OPENABLE"] else ""
        return "IsIn_" + item + "_" + box + extra
    if cond == "IsOpen":
        return "IsOpen_" + g(dom, "OPENABLE")
    if cond == "IsClose":
        return "IsClose_" + g(dom, "OPENABLE")
    if cond == "IsSwitchedOn":
        return "IsSwitchedOn_" + g(dom, "TOGGLEABLE")
    if cond == "IsSwitchedOff":
        return "IsSwitchedOff_" + g(dom, "TOGGLEABLE")
    if cond == "IsNear_self":
        return "IsNear_self_" + g(dom, "ALL_OBJECTS")
    raise ValueError(cond)

def parse(s):
    head, args = s.split("_", 1)
    return head, args.split("_")

def has_conflict(goals):
    parsed = [parse(s) for s in goals]
    for i, (h1, a1) in enumerate(parsed):
        for j, (h2, a2) in enumerate(parsed):
            if i >= j:
                continue
            if {h1, h2} == {"IsSwitchedOn", "IsSwitchedOff"} and a1 == a2:
                return True
            pos = {}
            for h, a in ((h1, a1), (h2, a2)):
                if h in ("IsIn", "IsOn") and len(a) == 2:
                    pos.setdefault(a[0], set()).add(a[1])
            if len(pos) == 1 and len(next(iter(pos.values()))) > 1:
                return True
            if h1 == "IsNear" and h2 == "IsNear":
                return True
    return False

CONDITION = ["IsOn", "IsIn", "IsOpen", "IsClose",
             "IsSwitchedOn", "IsSwitchedOff", "IsNear_self"]
EASY = ["IsOn", "IsIn", "IsOpen", "IsNear_self"]

def gen(dom, level, n, st):
    pool = [c for c in (EASY if level == "easy" else CONDITION)
            if dom[{"IsOn": "PICKUPABLE", "IsIn": "RECEPTACLES", "IsOpen": "OPENABLE",
                    "IsClose": "OPENABLE", "IsSwitchedOn": "TOGGLEABLE",
                    "IsSwitchedOff": "TOGGLEABLE", "IsNear_self": "ALL_OBJECTS"}[c]]]
    out, guard, rej = [], 0, {"conflict": 0, "degenerate/不兼容": 0}
    while len(out) < n:
        guard += 1
        if guard > 200000:
            raise RuntimeError("过滤太严: %s" % rej)
        k = {"easy": 1, "medium": random.randint(1, 2), "hard": random.randint(1, 3)}[level]
        goals = []
        for _ in range(k):
            one = goal_of(dom, random.choice(pool), st)
            if one is None:
                rej["degenerate/不兼容"] += 1
            else:
                goals.append(one)
        if not goals or has_conflict(goals):
            rej["conflict"] += 1
            continue
        out.append(" & ".join(goals))
    print("  %s: 生成 %d (拒绝: %s)" % (level, n, rej))
    return out

for sc in SCENES:
    dom = scene_dom(sc)
    print("\n%s 论域: %s" % (sc, {k: len(v) for k, v in dom.items()}))
    random.seed(0)                            # 每场景独立定种子
    for level in ("easy", "medium", "hard"):
        goals = gen(dom, level, 100, random)
        path = "ai2_%s_test_100_%s.txt" % (level, sc)
        with open(path, "w") as f:
            for i, goal in enumerate(goals, 1):
                f.write(str(i) + "\nEnvironment:1\nInstruction:\nGoals: " + goal
                        + "\nOptimal Actions:\nVital Action Predicates:\n"
                          "Vital Objects:\n\n")
        print("  OK " + path + "  示例: " + goals[0])
