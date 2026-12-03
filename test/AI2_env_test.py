"""Minimal integration test: BTGym + AI2-THOR.
Run: xvfb-run -a python AI2_env_test.py
"""
import btgym

print("Creating env AI-PutAppleInFridge ...")
env = btgym.make("AI-PutAppleInFridge")

print("\n=== property sets (from metadata) ===")
for k in ("PICKUPABLE", "OPENABLE", "TOGGLEABLE", "RECEPTACLES"):
    s = getattr(type(env).__mro__[0], "prop_sets", None)
print("PICKUPABLE:", sorted(env.prop_sets["PICKUPABLE"])[:8], "...")
print("OPENABLE:", sorted(env.prop_sets["OPENABLE"])[:8], "...")

print("\n=== initial condition_set ===")
for c in sorted(env.agents[0].condition_set):
    print("  ", c)

print("\n=== behavior lib actions ===")
acts = list(env.behavior_lib["Action"].keys())
print("  ", acts)

print("\n=== run script: walk -> grab -> open fridge -> putin -> close ===")
env.run_script(["[Walk] <apple> (1)"])
env.run_script(["[Grab] <apple> (1)"])
env.run_script(["[Walk] <fridge> (1)"])
env.run_script(["[Open] <fridge> (1)"])
env.run_script(["[PutIn] <apple> (1) <fridge> (1)"])
env.run_script(["[Close] <fridge> (1)"])

print("\n=== final condition_set (key predicates) ===")
cs = env.agents[0].condition_set
for key in ("IsIn(apple,fridge)", "IsClose(fridge)", "IsHandEmpty(self)"):
    print(f"   {key}: {key in cs}")

print("\n=== task_finished:", env.task_finished(), "===")

env.close()
print("\nAI2Thor env test OK!")
