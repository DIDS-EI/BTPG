# AI2_exec_record.py v2 —— 录屏版(整文件重建, grab()含空帧过滤)
# 用法: python AI2_exec_record.py <csv> <行id> [每tick时长秒=1.0] [视频fps=4]
import sys, os, time, math, subprocess
import numpy as np
from PIL import Image
import pandas as pd
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface

HERE      = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.expanduser("~/BTGym-main/ai2_record")
os.makedirs(VIDEO_DIR, exist_ok=True)
CSV     = sys.argv[1]
ROW     = int(sys.argv[2])
TICKSEC = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
FPS     = int(sys.argv[4]) if len(sys.argv) > 4 else 4
RES_X, RES_Y = 1280, 720
SNAP = 0.25

try:
    import imageio.v2 as imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False
    print("(未装 imageio: pip install imageio imageio-ffmpeg; 将退化为 PNG 序列)")

def maximize_window():
    for title in ("AI2-THOR", "ai2thor", "Unity", "AI2"):
        try:
            r = subprocess.run(["wmctrl", "-r", title, "-b", "add,maximized_vert,maximized_horz"],
                               capture_output=True, timeout=5)
            if r.returncode == 0:
                print("窗口已最大化"); return
        except FileNotFoundError:
            return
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
    cands = []
    par_id = item.get("parentReceptacle")
    if par_id:
        p = next((x for x in ctrl.last_event.metadata["objects"]
                  if x["objectId"] == par_id), None)
        if p and p.get("openable") and not p.get("isOpen"):
            cands.append(p)
    for x in ctrl.last_event.metadata["objects"]:
        bb = x.get("axisAlignedBoundingBox")
        if not bb or not x.get("openable") or x.get("isOpen"):
            continue
        inside = (abs(item["position"]["x"] - bb["center"]["x"]) <= bb["size"]["x"] / 2 + 0.02 and
                  abs(item["position"]["y"] - bb["center"]["y"]) <= bb["size"]["y"] / 2 + 0.02 and
                  abs(item["position"]["z"] - bb["center"]["z"]) <= bb["size"]["z"] / 2 + 0.02)
        if inside and x["objectId"] not in [c["objectId"] for c in cands]:
            cands.append(x)
    for c in cands:
        ev = ctrl.step(action="OpenObject", objectId=c["objectId"], raise_for_failure=False)
        if ev.metadata["lastActionSuccess"]:
            print("  [镜头] 已自动开门暴露目标: %s" % c["objectId"].split("|")[0])

def aim_camera(ctrl, item):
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
    print("  [镜头] 目标仍不可见——可能被遮挡(取证段已收录关门全景)")
    return False

def physical_verdict(ctrl, item_name, tgt_name):
    meta = ctrl.last_event.metadata["objects"]
    o = next((x for x in meta if x["objectType"].lower() == item_name), None)
    ts = [x for x in meta if x["objectType"].lower() == tgt_name]
    if not o or not ts:
        return "对象缺失"
    if (o.get("parentReceptacle") or "").lower().startswith(tgt_name):
        return "✅ 物理容器化(parent)"
    if o.get("isPickedUp"):
        return "❌ 仍在手中"
    obb = o.get("axisAlignedBoundingBox")
    op = o["position"]
    t = min(ts, key=lambda x: ((x["position"]["x"] - op["x"]) ** 2 +
                               (x["position"]["z"] - op["z"]) ** 2))
    bb = t.get("axisAlignedBoundingBox")
    if not bb:
        return "对象缺失(无AABB)"
    c, s = bb["center"], bb["size"]
    horiz = (abs(op["x"] - c["x"]) <= s["x"] / 2 + 0.10 and
             abs(op["z"] - c["z"]) <= s["z"] / 2 + 0.10)
    half = obb["size"]["y"] / 2 if obb else 0.03
    bottom, top = c["y"] - s["y"] / 2, c["y"] + s["y"] / 2
    if tgt_name == "floor":
        inside = horiz and op["y"] < bottom + 0.15
    else:
        inside = horiz and (bottom - 0.05 <= op["y"] <= top + half + 0.05)
    return "✅ 物理落地" if inside else "❌ 偏离目标"

# ================= 主流程 =================
row = pd.read_csv(os.path.join(HERE, CSV)).iloc[ROW]
print("选中行:", dict(row[["id", "goals", "success", "cost"]]))
goal_set = to_bracket(row["goals"])
print("目标(括号格式):", goal_set)

env = btgym.make("AI-PutAppleInFridge")
ctrl = env.controller if hasattr(env, "controller") else env.sim

def grab():
    """抓帧(带空帧/异常过滤, 修复 '|O' dtype 崩溃)"""
    try:
        fr = ctrl.last_event.frame
        if fr is None:
            return None
        arr = np.asarray(fr, dtype=np.uint8)
        if arr.ndim != 3 or arr.size == 0:
            return None
        return arr.copy()
    except Exception:
        return None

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

frames = []
f0 = grab()
if f0 is not None:
    frames.append(f0)

agent = env.agents[0]
done = False
for i in range(40):
    env.time = i + 1
    agent.next_response_time = i + 0.5
    agent.step()
    n_snap = max(1, int(TICKSEC / SNAP))
    for _ in range(n_snap):
        f = grab()
        if f is not None:
            frames.append(f)
        time.sleep(SNAP)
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

# ---- 取证段(片尾): 关门全景 → 开门 → 瞄准特写 ----
if item:
    meta = ctrl.last_event.metadata["objects"]
    o = next((x for x in meta if x["objectType"].lower() == item), None)
    f = grab()
    if f is not None:
        frames.append(f)
        Image.fromarray(f).save(os.path.join(HERE, "final_wide.png"))
    if o:
        unhide_container(ctrl, o)
        f = grab()
        if f is not None:
            frames.append(f)
        o = next((x for x in ctrl.last_event.metadata["objects"]
                  if x["objectType"].lower() == item), o)
        aim_camera(ctrl, o)
        for _ in range(8):
            f = grab()
            if f is not None:
                frames.append(f)
            time.sleep(SNAP)
        try:
            Image.fromarray(ctrl.last_event.frame).save(os.path.join(HERE, "final_state.png"))
            print("特写截图: final_state.png")
        except Exception:
            pass

    if pred in ("IsOn", "IsIn"):
        print("物理判定: %s" % physical_verdict(ctrl, item, tgt))

env.close()

# ---- 拼 MP4(写入前再过滤一次, 双保险) ----
frames = [f for f in frames if f is not None and np.asarray(f).ndim == 3]
if item and tgt:
    vname = "bt_id%s_%s_%s.mp4" % (row["id"], item, tgt)
else:
    vname = "bt_id%s.mp4" % row["id"]
vpath = os.path.join(VIDEO_DIR, vname)
if HAS_IMAGEIO and frames:
    w = imageio.get_writer(vpath, fps=FPS)
    for f in frames:
        w.append_data(f)
    w.close()
    print("视频已保存: %s  (%d 帧 / %.1f 秒)" % (vpath, len(frames), len(frames) / FPS))
elif frames:
    png_dir = os.path.join(VIDEO_DIR, vname.replace(".mp4", "_frames"))
    os.makedirs(png_dir, exist_ok=True)
    for k, f in enumerate(frames):
        Image.fromarray(f).save(os.path.join(png_dir, "f%04d.png" % k))
    print("imageio 不可用, 已存 PNG 序列: %s" % png_dir)
