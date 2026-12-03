# Put.py v7 —— sink→SinkBasin 映射; 配方重排(常规沉降→冻结→强制); 每配方验证容器化
import itertools
from btgym.envs.AI2Thor.exec_lib._base.ATAction import ATAction
from btgym.behavior_tree import Status


class Put(ATAction):
    can_be_expanded = True
    num_args = 2
    valid_args = list(itertools.product(ATAction.PICKUPABLE, ATAction.SURFACES))

    @classmethod
    def get_info(cls, *arg):
        info = {}
        info["pre"] = {f"IsHolding(self,{arg[0]})", f"IsNear(self,{arg[1]})"}
        info["add"] = {f"IsOn({arg[0]},{arg[1]})", "IsHandEmpty(self)"}
        info["del_set"] = {f"IsHolding(self,{arg[0]})"}
        info["cost"] = 10
        return info

    def _resolve_target(self, target_name):
        meta = self.env.controller.last_event.metadata["objects"]
        t = next((o for o in meta if o["objectType"].lower() == target_name), None)
        if t is None:
            return None
        if target_name == "sink":            # Sink 本体不可放置, 用其水槽盆
            basin = next((o for o in meta if o["objectType"].lower() == "sinkbasin"), None)
            if basin is not None:
                t = basin
        return t

    def _contained_ok(self, item_name, target, target_name):
        meta = self.env.controller.last_event.metadata["objects"]
        o = next((x for x in meta if x["objectType"].lower() == item_name), None)
        if o is None or o.get("isPickedUp"):
            return False
        if (o.get("parentReceptacle") or "").lower().startswith(target_name):
            return True
        bb = target.get("axisAlignedBoundingBox")
        if not bb:
            return False
        obb = o.get("axisAlignedBoundingBox")
        half = obb["size"]["y"] / 2 if obb else 0.03
        c, s = bb["center"], bb["size"]
        horiz = (abs(o["position"]["x"] - c["x"]) <= s["x"] / 2 + 0.10 and
                 abs(o["position"]["z"] - c["z"]) <= s["z"] / 2 + 0.10)
        bottom, top = c["y"] - s["y"] / 2, c["y"] + s["y"] / 2
        if target_name == "floor":           # 地面: 任意位置贴地即可
            return horiz and o["position"]["y"] < bottom + 0.15
        return horiz and (bottom - 0.05 <= o["position"]["y"] <= top + half + 0.05)

    def update(self):
        ctrl = self.env.controller
        item_name, target_name = self.args[0].lower(), self.args[1].lower()
        target = self._resolve_target(target_name)
        if target is None:
            print("  [Put] 目标不存在:", target_name)
            return Status.FAILURE

        if self._contained_ok(item_name, target, target_name):     # 幂等
            self.change_condition_set()
            return Status.RUNNING

        ok, last_err = False, ""
        for fa, ps in ((False, False), (True, True), (True, False)):
            ev = ctrl.step(action="PutObject", objectId=target["objectId"],
                           forceAction=fa, placeStationary=ps, raise_for_failure=False)
            if ev.metadata["lastActionSuccess"] and self._contained_ok(item_name, target, target_name):
                ok = True
                break
            if not ev.metadata["lastActionSuccess"]:
                last_err = ev.metadata.get("errorMessage", "?")[:80]
        if not ok and self._contained_ok(item_name, target, target_name):
            ok = True                            # 物理沉降后最终到位
        if ok:
            self.change_condition_set()
            return Status.RUNNING
        print("  [Put] 放置最终失败:", last_err)
        return Status.FAILURE
