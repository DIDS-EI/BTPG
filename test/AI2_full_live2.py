# AI2_full_live2.py —— 慢速演示版：每个动作停留观察 + 镜头对准目标
# 运行: python AI2_full_live2.py
import time, math, re, os
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface

SLOW = 3.0   # 每个动作后停留秒数，想更慢改大

env = btgym.make("AI-PutAppleInFridge")
ctrl = env.controller if hasattr(env, "controller") else env.sim

# ---------- 规划 ----------
cur_cond_set = env.agents[0].condition_set
algo = BTExpInterface(
    env.behavior_lib, cur_cond_set=cur_cond_set,
    priority_act_ls=["PutIn(apple,fridge)", "Open(fridge)", "Walk(fridge)",
                     "Walk(apple)", "Grab(apple)", "Close(fridge)"],
    key_predicates=["PutIn", "Grab", "Walk", "Open", "Close"],
    key_objects=["apple", "fridge"],
    selected_algorithm="opt", mode="small-predicate-objs",
)
algo.process([{"IsIn(apple,fridge)"}])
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

# ---------- 让镜头转向某物体（best-effort，原地旋转不移动） ----------
def face_object(obj_name):
    try:
        ev = ctrl.last_event
        agent = ev.metadata["agent"]["position"]
        target = next((o for o in ev.metadata["objects"]
                       if o["objectType"].lower() == obj_name.lower()), None)
        if target is None:
            return
        dx = target["position"]["x"] - agent["x"]
        dz = target["position"]["z"] - agent["z"]
        yaw = math.degrees(math.atan2(dx, dz))
        ctrl.step(action="TeleportFull",
                  position=dict(x=agent["x"], y=agent["y"], z=agent["z"]),
                  rotation=dict(x=0, y=yaw, z=0),
                  horizon=0, forceVisible=False, raise_for_failure=False)
    except Exception:
        pass

# ---------- 开场：先看初始场景和苹果 ----------
face_object("apple")
print(">>> 开场：初始场景，看向苹果。%d 秒后开始执行 ..." % int(SLOW))
time.sleep(SLOW)

# ---------- 逐动作慢速执行 ----------
agent = env.agents[0]
finished, ticks = False, 0
for i in range(30):
    env.time = i + 1
    agent.next_response_time = i + 0.5
    agent.step()
    ticks += 1

    # 从行为树本次 tick 输出里提取当前动作名
    out = agent.bt.visitor.output_str
    lines = [l for l in out.splitlines() if l.strip()]
    running = [l for l in lines if "running" in l]
    act_name = running[0].split(".")[-1].strip() if running else (lines[0] if lines else "")
    print(f"[tick {ticks}] {act_name}")

    # 镜头对准动作目标：两参数看后者(容器)，单参数看该物体
    m = re.search(r"\((.*?)\)", act_name)
    if m:
        parts = [p.strip() for p in m.group(1).split(",")]
        target = parts[-1] if len(parts) > 1 else parts[0]
        if target != "self":
            face_object(target)

    # 停留，供观察
    time.sleep(SLOW)

    finished = env.task_finished()
    if finished:
        break

print(f"finished={finished} after {ticks} ticks")
print("IsIn(apple,fridge):", "IsIn(apple,fridge)" in agent.condition_set)
input(">>> 完成！窗口可自由观察，按回车退出...")
env.close()
