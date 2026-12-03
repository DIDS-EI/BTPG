# AI2_full_live3.py —— 修复版：正确显示动作名 + 镜头自动对准目标
# 运行: python AI2_full_live3.py
import time, math
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface

SLOW = 3.0     # 每个动作停留秒数
YAW_FLIP = 0   # 如果发现镜头总是背对目标，改成 1 再跑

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

# ---------- 镜头转向目标物体（修正后的 TeleportFull 参数） ----------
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
                       horizon=0,
                       standing=True,
                       raise_for_failure=False)
        if not ok.metadata["lastActionSuccess"]:
            print("  (转向失败:", ok.metadata["errorMessage"][:60], ")")
    except Exception as e:
        print("  (face_object 异常:", e, ")")

# ---------- 开场：看苹果 ----------
face_object("apple")
print(">>> 开场：初始场景，镜头对准苹果，%d 秒后开始 ..." % int(SLOW))
time.sleep(SLOW)

# ---------- 逐动作慢速执行 ----------
agent = env.agents[0]
finished, ticks = False, 0
for i in range(30):
    env.time = i + 1
    agent.next_response_time = i + 0.5
    agent.step()
    ticks += 1

    # 正确提取本次执行的动作行（AI2 动作状态是 SUCCESS）
    lines = [l for l in agent.bt.visitor.output_str.splitlines() if l.strip()]
    act_lines = [l for l in lines if l.startswith("Action")]
    act_name = act_lines[-1].split(":")[0].replace("Action", "").strip() if act_lines else "?"
    print(f"[tick {ticks}] {act_name}")

    # 镜头对准目标：双参数动作看第二个（容器/目标位置），单参数看自身
    if "(" in act_name:
        args = act_name[act_name.index("(")+1:act_name.rindex(")")].split(",")
        target = args[1].strip() if len(args) > 1 else args[0].strip()
        if target != "self":
            face_object(target)

    time.sleep(SLOW)

    finished = env.task_finished()
    if finished:
        break

print(f"finished={finished} after {ticks} ticks")
print("IsIn(apple,fridge):", "IsIn(apple,fridge)" in agent.condition_set)
input(">>> 完成！窗口可自由观察，按回车退出...")
env.close()
