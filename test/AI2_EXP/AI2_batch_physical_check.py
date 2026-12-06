# AI2_batch_physical_check.py v1.4 —— reset先行(杀状态污染) + 几何不匹配归因 + 退化目标跳过
# 用法: xvfb-run -a python AI2_batch_physical_check.py <csv> [每类抽几条=3] [每tick停顿=0.5]
import sys, os, time, math, random
import pandas as pd
from PIL import Image
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface

HERE = os.path.dirname(os.path.abspath(__file__))
CSV  = sys.argv[1]
SCENE = None
if ":" in CSV:                       # 用法: ai2_xxx_FloorPlan23.txt:23
    CSV, SCENE = CSV.rsplit(":", 1)
    CSV = CSV.rsplit("/", 1)[-1]
PERC = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SLOW = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
EVID = os.path.join(HERE, "evidence", "batch")
os.makedirs(EVID, exist_ok=True)

def to_bracket(goal_str):
    out = set()
    for p in goal_str.split("&"):
        p = p.strip()
        head, args = p.split("_", 1)
        if head == "IsNear":
            _, obj = args.split("_", 1)
            out.add("IsNear(self,%s)" % obj)
        elif "_" in args:
            a, b = args.split("_", 1)
            out.add("%s(%s,%s)" % (head, a, b))
        else:
            out.add("%s(%s)" % (head, args))
    return out

def parse_goal(goal_set):
    dual = single = None
    for g in goal_set:
        inner = g[g.index("(") + 1:g.index(")")]
        parts = [t.strip() for t in inner.split(",")]
        head = g[:g.index("(")]
        if len(parts) == 2 and parts[0] != "self":
            dual = (head, parts[0], parts[1])
        else:
            single = (head, parts[-1])
    return dual, single

def categorize(goals_str):
    parts = [p.strip() for p in goals_str.split("&")]
    first = parts[0].split("_")[0]
    if first == "IsIn":
        tgt = [p for p in parts if p.startswith("IsIn")][0]
        box = tgt.split("_")[-1]
        return "IsIn-容器" if box in ("fridge", "cabinet", "drawer", "microwave") else "IsIn-表面"
    return {"IsOn": "IsOn-叠放", "IsOpen": "开合", "IsClose": "开合",
            "IsSwitchedOn": "开关", "IsSwitchedOff": "开关", "IsNear": "走近"}.get(first, "其他")

def physical_verdict(ctrl, dual, single):
    meta = ctrl.last_event.metadata["objects"]
    ag = ctrl.last_event.metadata["agent"]["position"]
    if dual:
        head, item_name, tgt_name = dual
        o = next((x for x in meta if x["objectType"].lower() == item_name), None)
        ts = [x for x in meta if x["objectType"].lower() == tgt_name]
        if not o or not ts:
            return "❌ 对象缺失"
        if (o.get("parentReceptacle") or "").lower().startswith(tgt_name):
            return "✅ 物理落地(parent)"
        if o.get("isPickedUp"):
            return "❌ 仍在手中"
        op = o["position"]
        t = min(ts, key=lambda x: ((x["position"]["x"] - op["x"]) ** 2 +
                                   (x["position"]["z"] - op["z"]) ** 2))
        bb = t.get("axisAlignedBoundingBox")
        if not bb:
            return "❌ 对象缺失(无AABB)"
        c, s = bb["center"], bb["size"]
        horiz = (abs(op["x"] - c["x"]) <= s["x"] / 2 + 0.10 and
                 abs(op["z"] - c["z"]) <= s["z"] / 2 + 0.10)
        obb = o.get("axisAlignedBoundingBox")
        half = obb["size"]["y"] / 2 if obb else 0.03
        bottom, top = c["y"] - s["y"] / 2, c["y"] + s["y"] / 2
        if tgt_name == "floor":
            inside = horiz and op["y"] < bottom + 0.15
        else:
            inside = horiz and (bottom - 0.05 <= op["y"] <= top + half + 0.05)
        return "✅ 物理落地" if inside else "❌ 偏离目标"
    else:
        head, obj_name = single
        o = next((x for x in meta if x["objectType"].lower() == obj_name), None)
        if o is None:
            return "❌ 对象缺失"
        if head == "IsNear":
            d = math.hypot(o["position"]["x"] - ag["x"], o["position"]["z"] - ag["z"])
            return ("✅ 物理落地(距离%.2fm)" % d) if d < 2.0 else "❌ 距离过远(%.2fm)" % d
        flag = {"IsOpen": o.get("isOpen"),
                "IsClose": not o.get("isOpen"),
                "IsSwitchedOn": o.get("isToggled"),
                "IsSwitchedOff": not o.get("isToggled")}.get(head)
        if flag is None:
            return "符号达成(无物理判据)"
        return "✅ 物理落地" if flag else "❌ 物理状态不符"

# ---- 抽样(跳过退化目标 x->x) ----
df = pd.read_csv(os.path.join(HERE, CSV))
df = df[df["success"] == True].copy()
df["cat"] = df["goals"].apply(categorize)
random.seed(0)
sample = []
for cat, grp in df.groupby("cat"):
    grp = grp[~grp["goals"].str.contains(r"IsOn_(\w+)_\1 &? ?$|IsOn_(\w+)_\2", regex=True)]
    grp = grp[~grp["goals"].apply(lambda s: any(
        (p.startswith("IsOn_") or p.startswith("IsIn_")) and
        len(p.split("_")) == 3 and p.split("_")[1] == p.split("_")[2]
        for p in s.split("&")))]
    take = grp.sample(n=min(PERC, len(grp)), random_state=0)
    for _, r in take.iterrows():
        sample.append((cat, r))
print("抽样 %d 条, 类别分布: %s" % (len(sample), df["cat"].value_counts().to_dict()))

if SCENE:
    from btgym.envs.AI2Thor.envs.put_apple_env import PutAppleInFridgeEnv
    env = PutAppleInFridgeEnv(scene="FloorPlan" + SCENE)
else:
    env = btgym.make("AI-PutAppleInFridge")
ctrl = env.controller if hasattr(env, "controller") else env.sim
try:
    ctrl.step(action="ChangeResolution", x=1280, y=720, raise_for_failure=True)
except Exception:
    pass

rows = []
for k, (cat, r) in enumerate(sample, 1):
    goal_set = to_bracket(r["goals"])
    dual, single = parse_goal(goal_set)
    item = dual[1] if dual else (single[1] if single else None)
    print("\n[%d/%d] id=%s [%s] %s" % (k, len(sample), r["id"], cat, r["goals"]))
    try:
        env.reset()                                    # ← v1.4关键: 先重置, 杀掉上一任务的状态污染
        cur_cond_set = env.agents[0].condition_set
        algo = BTExpInterface(env.behavior_lib, cur_cond_set=cur_cond_set,
                              selected_algorithm="opt", mode="big", time_limit=10)
        algo.process([goal_set])
        ptml, cost, expanded = algo.post_process()
        BTML = os.path.join(HERE, "exec_tree.btml")
        with open(BTML, "w") as f:
            f.write(ptml)
        bt = BehaviorTree(BTML, env.behavior_lib)
        env.agents[0].bind_bt(bt)
        env.reset()
        agent = env.agents[0]

        m0 = ctrl.last_event.metadata["objects"]
        o0 = next((x for x in m0 if x["objectType"].lower() == (item or "").lower()), None)
        vis0 = o0.get("visible") if o0 else None

        pre = ""
        if o0 is None:
            pre = "❌ 对象缺失(场景无此物体)"
        elif dual and dual[1] == dual[2]:
            pre = "⚠️ 退化目标(自环,跳过)"
        else:
            par = o0.get("parentReceptacle")
            if par:
                p0 = next((x for x in m0 if x["objectId"] == par), None)
                if p0 and p0.get("openable") and not p0.get("isOpen"):
                    pre = "❌ 感知缺失(初始在关闭容器内)"
        if pre:
            print("  预分类:", pre)
            rows.append(dict(id=r["id"], cat=cat, goals=r["goals"],
                             symbolic=False, verdict=pre, ticks=0, visible0=vis0))
            continue

        ok_sym, ticks = False, 0
        for i in range(25):
            env.time = i + 1
            agent.next_response_time = i + 0.5
            agent.step()
            ticks = i + 1
            if goal_set <= agent.condition_set:
                ok_sym = True
                break
        if not ok_sym:
            o_end = next((x for x in ctrl.last_event.metadata["objects"]
                          if x["objectType"].lower() == (item or "").lower()), None)
            if o_end is not None and o_end.get("isPickedUp"):
                verdict = "❌ 几何不匹配(物体放不进目标)"      # 抓住了却放不下=尺寸问题
            elif vis0 is False:
                verdict = "❌ 感知缺失(目标初始不可见)"
            else:
                verdict = "❌ 执行未达成"
        else:
            verdict = physical_verdict(ctrl, dual, single)
        try:
            tag = (dual[2] if dual else (single[1] if single else "goal"))
            Image.fromarray(ctrl.last_event.frame).save(
                os.path.join(EVID, "id%s_%s.png" % (r["id"], tag)))
        except Exception:
            pass
        print("  结果: %s (tick=%d)" % (verdict, ticks))
        rows.append(dict(id=r["id"], cat=cat, goals=r["goals"],
                         symbolic=ok_sym, verdict=verdict, ticks=ticks, visible0=vis0))
    except Exception as e:
        print("  异常: %s" % type(e).__name__)
        rows.append(dict(id=r["id"], cat=cat, goals=r["goals"],
                         symbolic=False, verdict="异常:" + type(e).__name__,
                         ticks=0, visible0=None))

env.close()
rdf = pd.DataFrame(rows)
out = os.path.join(HERE, CSV.replace("_results.csv", "") + "_physical_sample.csv")
rdf.to_csv(out, index=False)
print("\n=== 批量物理抽验汇总 ===")
print(rdf["verdict"].value_counts().to_string())
print("证据图: %s  |  结果表: %s" % (EVID, out))
