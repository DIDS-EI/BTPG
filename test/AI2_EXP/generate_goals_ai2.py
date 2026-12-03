# generate_goals_ai2.py v4 —— 加入矛盾目标过滤
# 运行: xvfb-run -a python generate_goals_ai2.py
import random
import btgym

print("Creating env (只取论域，读完即关)...")
env = btgym.make("AI-PutAppleInFridge")
from btgym.envs.AI2Thor.exec_lib._base.ATAction import ATAction as A

DOM = {k: sorted(getattr(A, k)) for k in
       ("PICKUPABLE", "OPENABLE", "TOGGLEABLE", "RECEPTACLES", "SURFACES", "ALL_OBJECTS")}
env.close()
print("论域规模:", {k: len(v) for k, v in DOM.items()})

def g(key):
    return random.choice(DOM[key])

def goal_of(cond):
    if cond == "IsOn":
        return "IsOn_" + g("PICKUPABLE") + "_" + g("SURFACES")
    if cond == "IsIn":
        item = g("PICKUPABLE")
        box = g("RECEPTACLES")
        extra = " & IsClose_" + box if box in DOM["OPENABLE"] else ""
        return "IsIn_" + item + "_" + box + extra
    if cond == "IsOpen":
        return "IsOpen_" + g("OPENABLE")
    if cond == "IsClose":
        return "IsClose_" + g("OPENABLE")
    if cond == "IsSwitchedOn":
        return "IsSwitchedOn_" + g("TOGGLEABLE")
    if cond == "IsSwitchedOff":
        return "IsSwitchedOff_" + g("TOGGLEABLE")
    if cond == "IsNear_self":
        return "IsNear_self_" + g("ALL_OBJECTS")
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
            # 同一开关物体既要求开又要求关
            if {h1, h2} == {"IsSwitchedOn", "IsSwitchedOff"} and a1 == a2:
                return True
            # 同一物体被要求出现在两个不同位置 (IsIn/IsOn 交叉)
            pos = {}
            for h, a in ((h1, a1), (h2, a2)):
                if h in ("IsIn", "IsOn") and len(a) == 2:
                    pos.setdefault(a[0], set()).add(a[1])
            allpos = set(pos.keys())
            if len(allpos) == 1:
                obj = next(iter(allpos))
                if len(pos[obj]) > 1:
                    return True
            # 两个 IsNear 矛盾(到达A必然离开B) 或 同物重复
            if h1 == "IsNear" and h2 == "IsNear":
                return True
    return False

CONDITION = ["IsOn", "IsIn", "IsOpen", "IsClose",
             "IsSwitchedOn", "IsSwitchedOff", "IsNear_self"]
EASY = ["IsOn", "IsIn", "IsOpen", "IsNear_self"]

def gen(level, n):
    out, guard = [], 0
    while len(out) < n:
        guard += 1
        if guard > 100000:
            raise RuntimeError("过滤太严凑不满, 检查 has_conflict")
        k = {"easy": 1, "medium": random.randint(1, 2),
             "hard": random.randint(1, 3)}[level]
        pool = EASY if level == "easy" else CONDITION
        goals = [goal_of(random.choice(pool)) for _ in range(k)]
        if not has_conflict(goals):
            out.append(" & ".join(goals))
    return out

if __name__ == "__main__":
    random.seed(0)
    for level in ("easy", "medium", "hard"):
        goals = gen(level, 100)
        path = "ai2_" + level + "_test_100.txt"
        with open(path, "w") as f:
            for i, goal in enumerate(goals, 1):
                f.write(str(i) + "\nEnvironment:1\nInstruction:\nGoals: " + goal
                        + "\nOptimal Actions:\nVital Action Predicates:\n"
                          "Vital Objects:\n\n")
        print("OK " + path + " 示例: " + goals[0])
