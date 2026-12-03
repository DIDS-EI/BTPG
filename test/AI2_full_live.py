# AI2_full_live.py —— BTGym 全流程（规划→符号验证→真实执行）+ WSLg 实时窗口
# 运行（不要加 xvfb-run）: python AI2_full_live.py
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface

# ---------- 1. 创建环境（Unity 窗口此时弹出）----------
env = btgym.make("AI-PutAppleInFridge")

# 自动定位 controller 对象（兼容不同属性名）
ctrl = None
for name in ("controller", "sim"):
    if hasattr(env, name) and hasattr(getattr(env, name), "step"):
        ctrl = getattr(env, name)
        break
assert ctrl is not None, "找不到controller，属性列表: " + str([a for a in dir(env) if not a.startswith('_')])

# ---------- 2. 规划：从目标自动生成行为树 ----------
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
print("planning OK, cost =", cost)

# ---------- 3. 加载行为树并绑定 ----------
bt = BehaviorTree(BTML, env.behavior_lib)
env.agents[0].bind_bt(bt)
env.reset()

# 提高分辨率（必须在 reset 之后，否则会被重置回 300x300）
try:
    ctrl.step(action="ChangeResolution", x=640, y=480, raise_for_failure=True)
    print("resolution: 640x480")
except Exception as e:
    print("分辨率调整跳过（不影响运行）:", e)

# 第三人称跟随相机（可选，失败不影响主窗口）
try:
    ctrl.step(action="AddThirdPartyCamera",
              position=dict(x=0, y=2.5, z=-1.5),
              rotation=dict(x=45, y=0, z=0),
              smoothFollow=True, followAgent=True)
    print("third-person camera added")
except Exception as e:
    print("第三人称相机跳过:", e)

# ---------- 4. 执行：逐 tick 推进行为树 ----------
agent = env.agents[0]
finished, ticks = False, 0
for i in range(30):
    env.time = i + 1
    agent.next_response_time = i + 0.5
    agent.step()
    ticks += 1
    finished = env.task_finished()
    if finished:
        break

print(f"finished={finished} after {ticks} ticks")
print("IsIn(apple,fridge):", "IsIn(apple,fridge)" in agent.condition_set)

input(">>> 任务完成！Unity 窗口可自由观察场景，按回车关闭...")
env.close()
