"""Full pipeline test: BTExpInterface plans a BT for AI2Thor env, verifies symbolically,
then executes in the real simulator.
Run: xvfb-run -a python AI2_full_test.py
"""
import time
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface
from btgym.envs.RobotHow.exec_lib._base.RHAction import RHAction

print("Creating env AI-PutAppleInFridge ...")
env = btgym.make("AI-PutAppleInFridge")

cur_cond_set = env.agents[0].condition_set
print("initial conditions:", len(cur_cond_set))

goal_set = [{"IsIn(apple,fridge)"}]
priority_act_ls = ["PutIn(apple,fridge)", "Open(fridge)", "Walk(fridge)", "Walk(apple)", "Grab(apple)", "Close(fridge)"]
key_predicates = ["IsIn", "IsHolding", "IsHandEmpty", "IsOpen", "IsClose", "IsNear"]
key_objects = ["apple", "fridge"]

algo = BTExpInterface(
    env.behavior_lib,
    cur_cond_set=cur_cond_set,
    priority_act_ls=priority_act_ls,
    key_predicates=key_predicates,
    key_objects=key_objects,
    selected_algorithm="opt",
    mode="small-predicate-objs",
    llm_reflect=False,
)

start_time = time.time()
algo.process(goal_set)
end_time = time.time()

ptml_string, cost, expanded_num = algo.post_process()
print("Expanded Conditions:", expanded_num)
print("planning_time_total:", round(end_time - start_time, 3))
print("cost_total:", cost)

with open("AI2_generated_bt.btml", "w") as f:
    f.write(ptml_string)
print("BTML saved to AI2_generated_bt.btml")

# ---- symbolic execution ----
print("\n=== symbolic BT execution ===")
state = set(cur_cond_set)
goal = goal_set[0]
error, state, act_num, current_cost, record_act_ls = algo.execute_bt(goal, state, verbose=True)
print("symbolic exec:", "OK" if not error else "FAILED", f"({act_num} actions)")

# ---- real simulator execution ----
if not error:
    print("\n=== real AI2-THOR execution via BehaviorTree ===")
    bt = BehaviorTree("AI2_generated_bt.btml", env.behavior_lib)
    env.agents[0].bind_bt(bt)
    env.reset()
    print("state after reset:", len(env.agents[0].condition_set))
    finished = env.task_finished()
    ticks = 0
    while not finished and ticks < 30:
        finished = env.step()
        ticks += 1
    print(f"finished={finished} after {ticks} ticks")
    cs = env.agents[0].condition_set
    print("IsIn(apple,fridge):", "IsIn(apple,fridge)" in cs)
else:
    print("skip real execution (symbolic failed)")

env.close()
print("\nAI2 full pipeline test done!")