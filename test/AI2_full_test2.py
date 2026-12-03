"""Full pipeline test v2: correct key_predicates (verb names), unpack execute_bt (6 vals)."""
import time
import btgym
from btgym import BehaviorTree
from btgym.algos.bt_autogen.main_interface import BTExpInterface

print("Creating env AI-PutAppleInFridge ...")
env = btgym.make("AI-PutAppleInFridge")

cur_cond_set = env.agents[0].condition_set
print("initial conditions:", len(cur_cond_set))

goal = {"IsIn(apple,fridge)"}
priority_act_ls = ["PutIn(apple,fridge)", "Open(fridge)", "Walk(fridge)", "Walk(apple)", "Grab(apple)", "Close(fridge)"]

algo = BTExpInterface(
    env.behavior_lib,
    cur_cond_set=cur_cond_set,
    priority_act_ls=priority_act_ls,
    key_predicates=["PutIn", "Grab", "Walk", "Open", "Close"],
    key_objects=["apple", "fridge"],
    selected_algorithm="opt",
    mode="small-predicate-objs",
    llm_reflect=False,
)
print("action space size:", len(algo.actions))

start_time = time.time()
algo.process([goal])
end_time = time.time()

ptml_string, cost, expanded_num = algo.post_process()
print("Expanded Conditions:", expanded_num)
print("planning time:", round(end_time - start_time, 3), "s")
print("cost_total:", cost)

with open("/home/wl/BTGym-main/test/AI2_generated_bt.btml", "w") as f:
    f.write(ptml_string)
print("BTML saved")

print("\n=== symbolic BT execution ===")
state = set(cur_cond_set)
error, state, act_num, current_cost, record_act_ls, tick_time = algo.execute_bt(goal, state, verbose=True)
print("symbolic exec:", "OK" if not error else "FAILED", f"({act_num} actions)")

if not error:
    print("\n=== real AI2-THOR execution ===")
    bt = BehaviorTree("/home/wl/BTGym-main/test/AI2_generated_bt.btml", env.behavior_lib)
    env.agents[0].bind_bt(bt)
    env.reset()

    # NOTE: env.time is wall-clock based; agent only ticks the BT every
    # response_frequency=1 REAL second. To make the test deterministic we
    # drive the clock manually: one forced BT tick per loop iteration.
    agent = env.agents[0]
    finished = False
    ticks = 0
    for i in range(30):
        env.time = i + 1
        agent.next_response_time = i + 0.5
        agent.step()
        ticks += 1
        finished = env.task_finished()
        if finished:
            break
    print(f"finished={finished} after {ticks} ticks")
    cs = agent.condition_set
    print("IsIn(apple,fridge):", "IsIn(apple,fridge)" in cs)
else:
    print("skip real execution")

env.close()
print("\nAI2 full pipeline test done!")