# AI2_full_live4.py —— 完整收尾版：抓苹果→放冰箱→关门
# 运行: python AI2_full_live4.py
import time, math
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface

SLOW = 3.0
YAW_FLIP = 0   # 镜头若总背对目标就改成 1

env = btgym.make("AI-PutAppleInFridge")
ctrl = env.controller if hasattr(env, "controller") else env.sim

# ---------- 规划：目标 = 苹果在冰箱里 且 冰箱门关上 ----------
cur_cond_set = env.agents[0].condition_set
algo = BTExpInterface(
    env.behavior_lib, cur_cond_set=cur_cond_set,
    priority_act_ls=["PutIn(apple,fridge)", "Open(fridge)", "Close(fridge)",
                     "Walk(fridge)", "Walk(apple)", "Grab(apple)"],
    key_predicates=["PutIn", "Grab", "Walk", "Open", "Close"],
    key_objects=["apple", "fridge"],
    selected_algorithm="opt", mode="small-predicate-objs",
)
algo.process([{"IsIn(apple,fridge)", "IsClose(fridge)"}])   # ← 关键：把关门放进目标
ptml, cost, exp = algo.post_process()
BTML = "/home/wl/BTGym-main/test/AI2_generated_bt.btml"
open(BTML, "w").write(ptml)

bt = BehaviorTree(BTML, env.behavior_lib)
env.agents[0].bind_bt(bt)
env.reset()
try:
    ctrl.step(action="ChangeResolution", x=640, y=480, raise_for_failure=True)
except Exception:
    pass

# ---------- 镜头转向（手持物品时自动降级为原地旋转） ----------
def face_object(obj_name):
    try:
        meta = ctrl.last_event.metadata
        ag = meta["agent"]["position"]
        target = next((o for o in meta["objects"]
                       if o["objectId"].split("|")[0].lower() == obj_name.lower()), None)
        if target is None:
            return
        dx = target["position"]["x"] - ag["x"]
        dz = target["position"]["z"] - ag["z"]
        if abs(dx) < 1e-4 and abs(dz) < 1e-4:
            return
        yaw = (math.degrees(math.atan2(dx, dz)) + YAW_FLIP * 180) % 360
        ok = ctrl.step(action="TeleportFull",
                       x=ag["x"], y=ag["y"], z=ag["z"],
                       rotation=dict(x=0, y=yaw, z=0),
                       horizon=0, standing=True, raise_for_failure=False)
        if not ok.metadata["lastActionSuccess"]:
            # 手里拿着东西时 TeleportFull 会被禁 → 原地 90° 旋转逼近
            diff = (yaw - meta["agent"]["rotation"]["y"]) % 360
            for _ in range(int(diff // 90)):
                ctrl.step(action="RotateRight", raise_for_failure=False)
    except Exception as e:
        print("  (face_object 异常:", e, ")")

# ---------- 开场 ----------
face_object("apple")
print(">>> 开场：镜头对准苹果，%d 秒后开始 ..." % int(SLOW))
time.sleep(SLOW)

# ---------- 逐动作慢速执行 ----------
agent = env.agents[0]
done, ticks = False, 0
for i in range(30):
    env.time = i + 1
    agent.next_response_time = i + 0.5
    agent.step()
    ticks += 1

    lines = [l for l in agent.bt.visitor.output_str.splitlines() if l.strip()]
    act_lines = [l for l in lines if l.startswith("Action")]
    act_name = act_lines[-1].split(":")[0].replace("Action", "").strip() if act_lines else "?"
    print(f"[tick {ticks}] {act_name}")

    if "(" in act_name:
        args = act_name[act_name.index("(")+1:act_name.rindex(")")].split(",")
        target = args[1].strip() if len(args) > 1 else args[0].strip()
        if target != "self":
            face_object(target)

    time.sleep(SLOW)

    # 结束条件：苹果进冰箱 且 门已关上
    done = ("IsIn(apple,fridge)" in agent.condition_set and
            "IsClose(fridge)" in agent.condition_set)
    if done:
        break

# ---------- 收尾：看一眼冰箱，确认门关上了 ----------
face_object("fridge")
time.sleep(SLOW)

print(f"done={done} after {ticks} ticks")
print("IsIn(apple,fridge):", "IsIn(apple,fridge)" in agent.condition_set)
print("IsClose(fridge):", "IsClose(fridge)" in agent.condition_set)
input(">>> 完成！按回车退出...")
env.close()
