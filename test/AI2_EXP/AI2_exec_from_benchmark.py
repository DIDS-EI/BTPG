# AI2_exec_from_benchmark.py v9 —— 本位机位优先 + AABB扫描自动开门 + 双截图
# 用法: python AI2_exec_from_benchmark.py <csv> <行id> [停顿秒]
import sys, os, time, math, subprocess
from PIL import Image
import pandas as pd
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface

HERE    = os.path.dirname(os.path.abspath(__file__))
CSV     = sys.argv[1]
ROW     = int(sys.argv[2])
SLOW    = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
RES_X, RES_Y = 1280, 720

def maximize_window():
    for title in ("AI2-THOR", "ai2thor", "Unity", "AI2"):
        try:
            r = subprocess.run(["wmctrl", "-r", title, "-b", "add,maximized_vert,maximized_horz"],
                               capture_output=True, timeout=5)
            if r.returncode == 0:
                print("窗口已最大化"); return
        except FileNotFoundError:
            print("(未装 wmctrl, 截图不受影响)"); return
        except Exception:
            pass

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
    for g in goal_set:
        inner = g[g.index("(") + 1:g.index(")")]
        parts = [t.strip() for t in inner.split(",")]
        if len(parts) == 2 and parts[0] != "self":
            return parts[0], parts[1], g[:g.index("(")]
    return None, None, None

def unhide_container(ctrl, item):
    """目标被关着的可开容器包住则自动开门; parent缺失时用AABB包含关系扫描"""
    cands = []
    par_id = item.get("parentReceptacle")
    if par_id:
        p = next((x for x in ctrl.last_event.metadata["objects"]
                  if x["objectId"] == par_id), None)
        if p and p.get("openable") and not p.get("isOpen"):
            cands.append(p)
    for x in ctrl.last_event.metadata["objects"]:          # AABB 包含扫描
        bb = x.get("axisAlignedBoundingBox")
        if not bb or not x.get("openable") or x.get("isOpen"):
            continue
        inside = (abs(item["position"]["x"] - bb["center"]["x"]) <= bb["size"]["x"] / 2 + 0.02 and
                  abs(item["position"]["y"] - bb["center"]["y"]) <= bb["size"]["y"] / 2 + 0.02 and
                  abs(item["position"]["z"] - bb["center"]["z"]) <= bb["size"]["z"] / 2 + 0.02)
        if inside and x["objectId"] not in [c["objectId"] for c in cands]:
            cands.append(x)
    opened = False
    for c in cands:
        ev = ctrl.step(action="OpenObject", objectId=c["objectId"], raise_for_failure=False)
        if ev.metadata["lastActionSuccess"]:
            print("  [镜头] 已自动开门暴露目标: %s" % c["objectId"].split("|")[0])
            opened = True
    return opened

def aim_camera(ctrl, item):
    """机位候选: agent当前站位优先, 再沿原方向后退; 按几何算俯仰(正=低头,负=抬头)"""
    md = ctrl.last_event.metadata
    ag = md["agent"]["position"]
    cam_y = (md.get("cameraPosition") or {}).get("y", ag["y"] + 0.676)
    tp = item["position"]
    bb = item.get("axisAlignedBoundingBox")
    aim_y = (bb["center"]["y"] + bb["size"]["y"] / 2) if bb else tp["y"]
    dx, dz = ag["x"] - tp["x"], ag["z"] - tp["z"]
    d_cur = math.hypot(dx, dz)
    if d_cur < 0.4:
        ux, uz = (dx / d_cur if d_cur else 1.0), (dz / d_cur if d_cur else 0.0)
        d_list = (0.8, 1.2, 1.6)
    else:
        ux, uz = dx / d_cur, dz / d_cur
        d_list = (d_cur, d_cur + 0.4, 1.6, 2.2)
    for d in d_list:
        px, pz = tp["x"] + ux * d, tp["z"] + uz * d
        hor = max(-30.0, min(60.0, math.degrees(math.atan2(cam_y - aim_y, d))))
        yaw = math.degrees(math.atan2(tp["x"] - px, tp["z"] - pz)) % 360
        ev = ctrl.step(action="TeleportFull", x=px, y=ag["y"], z=pz,
                       rotation=dict(x=0, y=yaw, z=0), horizon=hor,
                       standing=True, raise_for_failure=False)
        if not ev.metadata["lastActionSuccess"]:
            continue
        o2 = next((x for x in ctrl.last_event.metadata["objects"]
                   if x["objectId"] == item["objectId"]), None)
        if o2 and o2.get("visible"):
            kind = "低头" if hor > 0 else "抬头"
            print("  [镜头] 瞄准成功: 距离=%.1fm %s%.1f°" % (d, kind, abs(hor)))
            return True
        last = (d, hor)
    try:
        print("  [镜头] 已到最佳机位(距离=%.1fm 俯仰=%.1f°)但目标仍不可见——被遮挡" % last)
    except Exception:
        print("  [镜头] 所有候选机位传送失败")
    return False

row = pd.read_csv(os.path.join(HERE, CSV)).iloc[ROW]
print("选中行:", dict(row[["id", "goals", "success", "cost"]]))
goal_set = to_bracket(row["goals"])
print("目标(括号格式):", goal_set)

env = btgym.make("AI-PutAppleInFridge")
ctrl = env.controller if hasattr(env, "controller") else env.sim

try:
    ctrl.step(action="ChangeResolution", x=RES_X, y=RES_Y, raise_for_failure=True)
    print("分辨率已设为 %dx%d" % (RES_X, RES_Y))
except Exception as e:
    print("分辨率调整失败:", e)

cur_cond_set = env.agents[0].condition_set
algo = BTExpInterface(env.behavior_lib, cur_cond_set=cur_cond_set,
                      selected_algorithm="opt", mode="big", time_limit=10)
algo.process([goal_set])
ptml, cost, expanded = algo.post_process()
BTML = os.path.join(HERE, "exec_tree.btml")
with open(BTML, "w") as f:
    f.write(ptml)
print("cost=%s expanded=%s" % (cost, expanded))

bt = BehaviorTree(BTML, env.behavior_lib)
env.agents[0].bind_bt(bt)
env.reset()
maximize_window()

agent = env.agents[0]
done = False
for i in range(40):
    env.time = i + 1
    agent.next_response_time = i + 0.5
    agent.step()
    time.sleep(SLOW)
    lines = [l for l in agent.bt.visitor.output_str.splitlines() if l.strip()]
    act = [l for l in lines if l.startswith("Action")]
    print("[tick %d] %s" % (i + 1, act[-1].split(":")[0] if act else "?"))
    if goal_set <= agent.condition_set:
        print(">>> 符号目标达成")
        done = True
        break
if not done:
    print(">>> tick 用尽未达成")

item, tgt, pred = parse_goal(goal_set)
if item:
    meta = ctrl.last_event.metadata["objects"]
    o = next((x for x in meta if x["objectType"].lower() == item), None)
    ts = [x for x in meta if x["objectType"].lower() == tgt]

    try:                                               # 全景(关门状态=grounding gap 证据)
        Image.fromarray(ctrl.last_event.frame).save(os.path.join(HERE, "final_wide.png"))
        print("全景截图: final_wide.png")
    except Exception as e:
        print("全景截图失败:", e)

    if o:
        unhide_container(ctrl, o)                      # ← 新: AABB扫描自动开门
        o = next((x for x in ctrl.last_event.metadata["objects"]
                  if x["objectType"].lower() == item), o)
        aim_camera(ctrl, o)                            # ← 新: 本位机位优先
        time.sleep(1.0)
        try:
            Image.fromarray(ctrl.last_event.frame).save(os.path.join(HERE, "final_state.png"))
            print("特写截图: final_state.png")
        except Exception as e:
            print("特写截图失败:", e)

    if o and ts and pred in ("IsOn", "IsIn"):
        obb = o.get("axisAlignedBoundingBox")
        o_bottom = o["position"]["y"] - (obb["size"]["y"] / 2 if obb else 0.03)
        print("--- 真实支撑面探测 ---")
        print("  %s 底部 y=%.3f (中心 %.3f)" % (item, o_bottom, o["position"]["y"]))
        support, support_top = None, None
        for x in ts:
            bbx = x.get("axisAlignedBoundingBox")
            if not bbx:
                continue
            topi = bbx["center"]["y"] + bbx["size"]["y"] / 2
            inside = (abs(o["position"]["x"] - bbx["center"]["x"]) <= bbx["size"]["x"] / 2 + 0.10 and
                      abs(o["position"]["z"] - bbx["center"]["z"]) <= bbx["size"]["z"] / 2 + 0.10)
            print("  候选 %s: 顶面y=%.3f | 正上方=%s" % (x["objectId"], topi, inside))
            if inside and topi <= o_bottom + 0.03:
                if support is None or topi > support_top:
                    support, support_top = x, topi
        if support is not None:
            bbs = support["axisAlignedBoundingBox"]
            half = (obb["size"]["y"] / 2 if obb else 0.03)
            rest = support_top + half
            dy = o["position"]["y"] - rest
            horiz = (abs(o["position"]["x"] - bbs["center"]["x"]) <= bbs["size"]["x"] / 2 + 0.10 and
                     abs(o["position"]["z"] - bbs["center"]["z"]) <= bbs["size"]["z"] / 2 + 0.10)
            par = (o.get("parentReceptacle") or "None")
            if o.get("isPickedUp"):
                verdict = "❌ 仍在手中"
            elif horiz and dy <= 0.03:
                verdict = "✅ 躺放正确(以真实支撑面为准)"
            elif horiz and -0.06 <= dy <= 0.03:
                verdict = "⚠️ 轻微沉入(%dmm)" % int(-dy * 1000)
            elif horiz:
                verdict = "❌ 悬空(高于支撑面 %.1fcm)" % (dy * 100)
            else:
                verdict = "❌ 掉落/偏离支撑面"
            print("  支撑面=%s 顶面y=%.3f | 躺放应停y=%.3f 实际=%.3f dy=%.3f | 水平=%s" %
                  (support["objectId"], support_top, rest, o["position"]["y"], dy, horiz))
            print("  判定: %s | parent=%s" % (verdict, par))
        else:
            print("  判定: ❌ 物体下方无可支撑面 → 真悬空")

input(">>> 按回车退出...")
env.close()
