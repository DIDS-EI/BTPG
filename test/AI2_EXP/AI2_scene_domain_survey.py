# AI2_scene_domain_survey.py v2 —— v1 + 四向偏移/预开门/CLOSED兜底
# 用法: xvfb-run -a python AI2_scene_domain_survey.py [场景号...]   (无参=全30)
import os, sys, json, time
import ai2thor
from ai2thor.controller import Controller

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "scene_domains.json")
_args = sys.argv[1:]
SCENES = ["FloorPlan" + n for n in _args] if _args else ["FloorPlan%d" % i for i in range(1, 31)]
SAVE_EVERY = 20
OFFSETS = ((0.7, 0.7), (-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7), (0.5, 0.5), (1.0, 1.0))

def load():
    if os.path.exists(OUT):
        return json.load(open(OUT))
    return {"_meta": {}, "scenes": {}, "compatibility": {}}

def save(D):
    with open(OUT + ".tmp", "w") as f:
        json.dump(D, f, ensure_ascii=False, indent=1)
    os.replace(OUT + ".tmp", OUT)

D = load()
compat = D.setdefault("compatibility", {})
probed = {(i, r) for i, d in compat.items() for r in d}
D["_meta"] = {"ai2thor_version": getattr(ai2thor, "__version__", "?"),
              "scenes_done": sorted(D["scenes"].keys()),
              "started": time.strftime("%F %T")}

controller = Controller(width=320, height=240)
print("ai2thor %s | 计划 %d | 已有场景 %d | 已探测对 %d"
      % (D["_meta"]["ai2thor_version"], len(SCENES), len(D["scenes"]), len(probed)))

t0 = time.time()
failed_items = set()
for si, scene in enumerate(SCENES, 1):
    if scene in D["scenes"]:
        print("[%d/%d] %s 已普查, 跳过" % (si, len(SCENES), scene)); continue
    controller.reset(scene=scene)
    objs = controller.last_event.metadata["objects"]
    dom = {
        "pickupable": sorted({o["objectType"] for o in objs if o["pickupable"]}),
        "receptacle": sorted({o["objectType"] for o in objs if o["receptacle"]}),
        "openable":   sorted({o["objectType"] for o in objs if o["openable"]}),
        "toggleable": sorted({o["objectType"] for o in objs if o["toggleable"]}),
    }
    cnt = {}
    for o in objs:
        if o["pickupable"]:
            cnt[o["objectType"]] = cnt.get(o["objectType"], 0) + 1
    dom["pickupable_counts"] = cnt
    D["scenes"][scene] = dom
    D["_meta"]["scenes_done"] = sorted(D["scenes"].keys())
    print("[%d/%d] %s: pickup=%d recep=%d open=%d toggle=%d (%.0fs)"
          % (si, len(SCENES), scene, len(dom["pickupable"]), len(dom["receptacle"]),
             len(dom["openable"]), len(dom["toggleable"]), time.time() - t0))
    save(D)

    recep_inst, item_inst = {}, {}
    for o in objs:
        if o["receptacle"] and o["objectType"] not in recep_inst:
            recep_inst[o["objectType"]] = o
        if o["pickupable"] and o["objectType"] not in item_inst:
            item_inst[o["objectType"]] = o
    todo = [(i, r) for i in dom["pickupable"] for r in dom["receptacle"]
            if (i, r) not in probed and r in recep_inst and i != r]
    if not todo:
        continue
    print("  兼容探测: %d 个新类型对" % len(todo))

    held, done_here = None, 0
    for k, (it, rt) in enumerate(todo, 1):
        if it in failed_items:
            continue
        if held != it:
            if held is not None:
                controller.step(action="DropHandObject", forceAction=True,
                                raise_for_failure=False)
            src = item_inst.get(it)
            ev = controller.step(action="PickupObject", objectId=src["objectId"],
                                 forceAction=True, raise_for_failure=False)
            if ev.metadata["lastActionSuccess"]:
                held = it
            else:
                failed_items.add(it)
                print("  [skip] %s 本场景无法抓取, 移交其他场景" % it)
                continue
        tgt = recep_inst[rt]
        tp, ag = tgt["position"], controller.last_event.metadata["agent"]["position"]

        # 预开门: openable 且关着 → 先贴近开门
        if tgt.get("openable") and not tgt.get("isOpen"):
            for ox, oz in ((0.8, 0.8), (-0.8, -0.8)):
                controller.step(action="TeleportFull", x=tp["x"] + ox, y=ag["y"],
                                z=tp["z"] + oz, rotation=dict(x=0, y=0, z=0), horizon=30,
                                forceAction=True, standing=True, raise_for_failure=False)
                ev0 = controller.step(action="OpenObject", objectId=tgt["objectId"],
                                      forceAction=True, raise_for_failure=False)
                if ev0.metadata["lastActionSuccess"]:
                    tgt = next(o for o in controller.last_event.metadata["objects"]
                               if o["objectId"] == tgt["objectId"])
                    break

        # 四向偏移 × fa 两档 × CLOSED 兜底
        verdict = None
        for dx, dz in OFFSETS:
            controller.step(action="TeleportFull", x=tp["x"] + dx, y=ag["y"],
                            z=tp["z"] + dz, rotation=dict(x=0, y=0, z=0), horizon=30,
                            forceAction=True, standing=True, raise_for_failure=False)
            for fa in (False, True):
                ev = controller.step(action="PutObject", objectId=tgt["objectId"],
                                     forceAction=fa, placeStationary=False,
                                     raise_for_failure=False)
                if ev.metadata["lastActionSuccess"]:
                    verdict = "ok"; held = None
                    break
                er = ev.metadata.get("errorMessage", "")
                if "not a valid Object Type" in er:
                    verdict = "incompatible_type"; break
                if "No valid positions" in er:
                    verdict = "space_uncertain"; continue
                if "CLOSED" in er:
                    controller.step(action="OpenObject", objectId=tgt["objectId"],
                                    forceAction=True, raise_for_failure=False)
                    verdict = None
                    continue
                verdict = "error:" + er[:60]
            if verdict in ("ok", "incompatible_type"):
                break

        compat.setdefault(it, {})[rt] = verdict or "space_uncertain"
        probed.add((it, rt)); done_here += 1
        if verdict == "ok":
            fixed = next((o for o in controller.last_event.metadata["objects"]
                          if o["objectType"] == it and
                          (o.get("parentReceptacle") or "").startswith(rt)), None)
            if fixed:
                ev = controller.step(action="PickupObject", objectId=fixed["objectId"],
                                     forceAction=True, raise_for_failure=False)
                if ev.metadata["lastActionSuccess"]:
                    held = it
        if k % SAVE_EVERY == 0:
            save(D)
    save(D)
    print("  本场景新探测 %d 对 (累计 %d)" % (done_here, len(probed)))

n_ok = sum(1 for d in compat.values() for v in d.values() if v == "ok")
n_inc = sum(1 for d in compat.values() for v in d.values() if v == "incompatible_type")
n_unc = sum(1 for d in compat.values() for v in d.values() if v == "space_uncertain")
n_err = sum(1 for d in compat.values() for v in d.values()
            if str(v).startswith(("error", "probe")))
D["_meta"]["compat_summary"] = {"ok": n_ok, "incompatible_type": n_inc,
                                "space_uncertain": n_unc, "error": n_err}
D["_meta"]["finished"] = time.strftime("%F %T")
save(D)
controller.stop()
print("\n=== 完成: 场景 %d | 对 %d (ok%d / 类型不兼容%d / 存疑%d / 错误%d) ==="
      % (len(D["scenes"]), n_ok + n_inc + n_unc + n_err, n_ok, n_inc, n_unc, n_err))
