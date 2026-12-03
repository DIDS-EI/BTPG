# AI2_full_record.py —— 录视频版：不依赖窗口是否显示（WSLg 丢窗也不怕）
# 运行: python AI2_full_record.py   （可加 xvfb-run 也可不加）
import os, time, cv2
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface

SLOW = 3.0
OUT = os.path.expanduser("~/BTGym-main/ai2_record")
os.makedirs(OUT, exist_ok=True)

env = btgym.make("AI-PutAppleInFridge")
ctrl = env.controller if hasattr(env, "controller") else env.sim

cur_cond_set = env.agents[0].condition_set
algo = BTExpInterface(
    env.behavior_lib, cur_cond_set=cur_cond_set,
    priority_act_ls=["PutIn(apple,fridge)", "Open(fridge)", "Close(fridge)",
                     "Walk(fridge)", "Walk(apple)", "Grab(apple)"],
    key_predicates=["PutIn", "Grab", "Walk", "Open", "Close"],
    key_objects=["apple", "fridge"],
    selected_algorithm="opt", mode="small-predicate-objs",
)
algo.process([{"IsIn(apple,fridge)", "IsClose(fridge)"}])
ptml, cost, exp = algo.post_process()
BTML = os.path.join(OUT, "AI2_generated_bt.btml")
open(BTML, "w").write(ptml)

bt = BehaviorTree(BTML, env.behavior_lib)
env.agents[0].bind_bt(bt)
env.reset()
try:
    ctrl.step(action="ChangeResolution", x=1280, y=720, raise_for_failure=True)
except Exception:
    pass

def face_object(obj_name):
    try:
        meta = ctrl.last_event.metadata
        ag = meta["agent"]["position"]
        target = next((o for o in meta["objects"]
                       if o["objectId"].split("|")[0].lower() == obj_name.lower()), None)
        if target is None: return
        dx, dz = target["position"]["x"] - ag["x"], target["position"]["z"] - ag["z"]
        if abs(dx) < 1e-4 and abs(dz) < 1e-4: return
        yaw = ( __import__('math').degrees(__import__('math').atan2(dx, dz)) ) % 360
        ok = ctrl.step(action="TeleportFull", x=ag["x"], y=ag["y"], z=ag["z"],
                       rotation=dict(x=0, y=yaw, z=0), horizon=0, standing=True,
                       raise_for_failure=False)
        if not ok.metadata["lastActionSuccess"]:
            diff = (yaw - meta["agent"]["rotation"]["y"]) % 360
            for _ in range(int(diff // 90)):
                ctrl.step(action="RotateRight", raise_for_failure=False)
    except Exception:
        pass

fp_frames, acts = [], []
face_object("apple")
time.sleep(SLOW)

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
        if target != "self": face_object(target)
    # 关键：帧从 event.frame 内存抓取，与窗口显示完全解耦
    fp = cv2.cvtColor(ctrl.last_event.frame, cv2.COLOR_RGB2BGR)
    cv2.putText(fp, f"tick {ticks}: {act_name}", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    fp_frames.append(fp)
    time.sleep(SLOW)
    done = ("IsIn(apple,fridge)" in agent.condition_set and
            "IsClose(fridge)" in agent.condition_set)
    if done: break

face_object("fridge")
fp = cv2.cvtColor(ctrl.last_event.frame, cv2.COLOR_RGB2BGR)
cv2.putText(fp, "DONE: fridge closed", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
fp_frames.append(fp)

def save_video(frames, path, fps=1):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames: vw.write(f)
    vw.release()

save_video(fp_frames, os.path.join(OUT, "demo_1fps.mp4"))          # 慢速版（报告用）
save_video(fp_frames, os.path.join(OUT, "demo_4fps.mp4"), fps=4)   # 快速版
print(f"done={done}, ticks={ticks}, 共 {len(fp_frames)} 帧")
print("视频已保存:", OUT)
env.close()
