import time
import btgym
from btgym.algos.bt_autogen.main_interface import BTExpInterface
from btgym.envs.RobotHow.exec_lib._base.RHAction import RHAction

# ===== 1. 初始化环境与初始状态 =====
env = btgym.make("VHT-PutMilkInFridge")

cur_cond_set = env.agents[0].condition_set = {"IsRightHandEmpty(self)", "IsLeftHandEmpty(self)", "IsStanding(self)"}
cur_cond_set |= {f'IsClose({arg})' for arg in RHAction.CAN_OPEN}
cur_cond_set |= {f'IsSwitchedOff({arg})' for arg in RHAction.HAS_SWITCH}
cur_cond_set |= {f'IsUnplugged({arg})' for arg in RHAction.HAS_PLUG}

# ===== 2. 手动指定目标（替代 LLM 的输出）=====
goal_set = [{'IsIn(cupcake,fridge)'}]
priority_act_ls = ['RightPutIn(cupcake,fridge)', 'Open(fridge)', 'Walk(fridge)',
                   'Walk(cupcake)', 'RightGrab(cupcake)']
key_predicates = ['IsIn', 'IsHolding', 'IsRightHandEmpty']
key_objects = ['cupcake', 'fridge']

# ===== 3. BT 算法生成行为树 =====
algo = BTExpInterface(env.behavior_lib, cur_cond_set=cur_cond_set,
                      priority_act_ls=priority_act_ls,
                      key_predicates=key_predicates, key_objects=key_objects,
                      selected_algorithm="opt", mode="small-predicate-objs",
                      llm_reflect=False)

start_time = time.time()
algo.process(goal_set)
end_time = time.time()

ptml_string, cost, expanded_num = algo.post_process()

# ===== 4. 输出结果 =====
print("生成的行为树 (BTML):")
print(ptml_string)
print("Expanded Conditions:", expanded_num)
print("planning_time:", end_time - start_time)
print("cost_total:", cost)

# 保存 BTML 文件
with open('my_generated_bt.btml', 'w') as f:
    f.write(ptml_string)

# ===== 5. 执行验证 =====
bt = BehaviorTree = None  # 占位，下面正确导入
from btgym import BehaviorTree
bt = BehaviorTree('my_generated_bt.btml', env.behavior_lib)
env.agents[0].bind_bt(bt)
env.reset()

goal = goal_set[0]
state = cur_cond_set
error, state, act_num, current_cost, record_act_ls = algo.execute_bt(goal, state, verbose=True)
print(f"执行了 {act_num - 1} 个动作步")
print("current_cost:", current_cost)
print("执行成功!" if not error else "执行失败!")