# AI2_benchmark.py v5 —— to_bracket 正确拆分双参数
import sys, os, time, random, traceback, numpy as np, pandas as pd
random.seed(0); np.random.seed(0)

from btgym.algos.bt_autogen.main_interface import BTExpInterface
from btgym.utils.read_dataset import read_dataset
import btgym

HERE = os.path.dirname(os.path.abspath(__file__))

def to_bracket(goal_str):
    out = set()
    for p in goal_str.split('&'):
        p = p.strip()
        head, args = p.split('_', 1)
        if head == 'IsNear':
            _, obj = args.split('_', 1)
            out.add(f'IsNear(self,{obj})')
        elif '_' in args:                        # 双参数：IsIn_a_b → IsIn(a,b)
            a, b = args.split('_', 1)
            out.add(f'{head}({a},{b})')
        else:                                    # 单参数：IsOpen_fridge → IsOpen(fridge)
            out.add(f'{head}({args})')
    return out

print("Creating env...")
env = btgym.make("AI-PutAppleInFridge")
lib = env.behavior_lib
cur_cond_set = {c for c in env.agents[0].condition_set if not c.startswith("IsNear")}
print(f"初始条件集: {len(cur_cond_set)} 个谓词")

ds_path = sys.argv[1] if os.path.isabs(sys.argv[1]) else os.path.join(HERE, sys.argv[1])
dataset = read_dataset(ds_path)
print(f"读入 {len(dataset)} 条目标\n")

rows, tb_shown = [], False
for n, d in enumerate(dataset):
    goal_set = to_bracket(' & '.join(d['Goals']))
    algo = BTExpInterface(lib, cur_cond_set=cur_cond_set, mode="big",
                          selected_algorithm="opt", time_limit=10)
    t0 = time.time()
    try:
        algo.process([goal_set])
        plan_time = time.time() - t0
        ptml, cost, expanded = algo.post_process()
        ok = algo.run_bt_from_start(goal_set, cur_cond_set)
        status = "OK" if ok else "unsolvable"
    except Exception:
        plan_time, cost, expanded, ok = time.time()-t0, None, None, False
        status = "ERROR"
        if not tb_shown:
            traceback.print_exc(); tb_shown = True
    rows.append(dict(id=n, goals=' & '.join(d['Goals']), success=ok,
                     expanded=expanded, time_s=round(plan_time,3), cost=cost, status=status))
    print(f"[{n+1}/{len(dataset)}] [{status}] {sorted(goal_set)} expanded={expanded} t={plan_time:.2f}s cost={cost}")

df = pd.DataFrame(rows)
out_csv = os.path.join(HERE, os.path.basename(ds_path).replace(".txt", "_results.csv"))
df.to_csv(out_csv, index=False)
ok_df = df[df.success == True]
print("\n=== summary ===")
print(f"success rate: {df.success.mean():.1%}")
if len(ok_df):
    print(f"solved avg: expanded={ok_df.expanded.mean():.1f} "
          f"time={ok_df.time_s.mean():.2f}s cost={ok_df.cost.mean():.1f}")
print("saved:", out_csv)
env.close()
