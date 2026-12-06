# AI2_compat_fill.py v1 —— 补测"场景共存但未探测"的兼容对
# 用法: xvfb-run -a python AI2_compat_fill.py [场景号...]  (默认 1 10 15 23)
import os, sys, json, time
from ai2thor.controller import Controller

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "scene_domains.json")
SCENES = ["FloorPlan" + s for s in (sys.argv[1:] or ["1", "10", "15", "23"])]
OFFSETS = ((0.7,0.7),(-0.7,-0.7),(0.7,-0.7),(-0.7,0.7),(0.5,0.5),(1.0,1.0))

D = json.load(open(OUT))
compat = D["compatibility"]
probed = {(i.lower(), r.lower()) for i, d in compat.items() for r in d}

# 共存但未探测的对(保留原始大小写)
want = {}
for sc in SCENES:
    d = D["scenes"][sc]
    for i in d["pickupable"]:
        for r in d["receptacle"]:
            if i.lower() != r.lower() and (i.lower(), r.lower()) not in probed:
                want.setdefault(sc, set()).add((i, r))
print("共存未探测:", {k: len(v) for k, v in want.items()})

controller = Controller(width=320, height=240)
t0 = time.time()
for sc, pairs in sorted(want.items()):
    controller.reset(scene=sc)
    objs = controller.last_event.metadata["objects"]
    item_inst, recep_inst = {}, {}
    for o in objs:
        n = o["objectId"].split("|")[0]
        if o["pickupable"] and n not in item_inst: item_inst[n] = o
        if o["receptacle"] and n not in recep_inst: recep_inst[n] = o
    todo = sorted(p for p in pairs if p[0] in item_inst and p[1] in recep_inst)
    print(f"[{sc}] 可测 {len(todo)} 对")
    held = None
    for k, (it, rt) in enumerate(todo, 1):
        tgt = recep_inst[rt]
        if held != it:
            if held is not None:
                controller.step(action="DropHandObject", forceAction=True, raise_for_failure=False)
                held = None
            ev = controller.step(action="PickupObject", objectId=item_inst[it]["objectId"],
                                 forceAction=True, raise_for_failure=False)
            if not ev.metadata["lastActionSuccess"]:
                continue                      # 不拉黑! 留给其他场景重试
            held = it
        tp, ag = tgt["position"], controller.last_event.metadata["agent"]["position"]
        if tgt.get("openable") and not tgt.get("isOpen"):
            for ox, oz in ((0.8,0.8),(-0.8,-0.8)):
                controller.step(action="TeleportFull", x=tp["x"]+ox, y=ag["y"], z=tp["z"]+oz,
                                rotation=dict(x=0,y=0,z=0), horizon=30,
                                forceAction=True, standing=True, raise_for_failure=False)
                ev0 = controller.step(action="OpenObject", objectId=tgt["objectId"],
                                      forceAction=True, raise_for_failure=False)
                if ev0.metadata["lastActionSuccess"]:
                    tgt = next(o for o in controller.last_event.metadata["objects"]
                               if o["objectId"] == tgt["objectId"])
                    break
        verdict = None
        for dx, dz in OFFSETS:
            controller.step(action="TeleportFull", x=tp["x"]+dx, y=ag["y"], z=tp["z"]+dz,
                            rotation=dict(x=0,y=0,z=0), horizon=30,
                            forceAction=True, standing=True, raise_for_failure=False)
            for fa in (False, True):
                ev = controller.step(action="PutObject", objectId=tgt["objectId"],
                                     forceAction=fa, placeStationary=False,
                                     raise_for_failure=False)
                if ev.metadata["lastActionSuccess"]:
                    verdict = "ok"; held = None; break
                er = ev.metadata.get("errorMessage", "")
                if "not a valid Object Type" in er:
                    verdict = "incompatible_type"; break
                if "No valid positions" in er:
                    verdict = "space_uncertain"; continue
                if "CLOSED" in er:
                    controller.step(action="OpenObject", objectId=tgt["objectId"],
                                    forceAction=True, raise_for_failure=False)
                    verdict = None; continue
                verdict = "error:" + er[:60]
            if verdict in ("ok", "incompatible_type"): break
        compat.setdefault(it, {})[rt] = verdict or "space_uncertain"
        probed.add((it.lower(), rt.lower()))
        if verdict == "ok":
            fixed = next((o for o in controller.last_event.metadata["objects"]
                          if o["objectId"].split("|")[0] == it and
                          (o.get("parentReceptacle") or "").startswith(rt)), None)
            if fixed:
                ev = controller.step(action="PickupObject", objectId=fixed["objectId"],
                                     forceAction=True, raise_for_failure=False)
                if ev.metadata["lastActionSuccess"]: held = it
        if k % 20 == 0:
            json.dump(D, open(OUT+".tmp", "w"), ensure_ascii=False, indent=1)
            os.replace(OUT+".tmp", OUT)
    print(f"  {sc} 完成 ({time.time()-t0:.0f}s)")
json.dump(D, open(OUT+".tmp", "w"), ensure_ascii=False, indent=1)
os.replace(OUT+".tmp", OUT)
controller.stop()

# 真实覆盖率: 共存对中有有效判定的比例
co = set()
for sc, d in D["scenes"].items():
    P = {x.lower() for x in d["pickupable"]}
    R = {x.lower() for x in d["receptacle"]}
    co |= {(i, r) for i in P for r in R if i != r}
pv = {(i.lower(), r.lower()) for i, d in compat.items() for r, v in d.items()
      if v in ("ok", "incompatible_type", "space_uncertain")}
print(f"共存对 {len(co)} | 有效判定 {len(co & pv)} | 覆盖率 {len(co & pv)/len(co)*100:.0f}%")
