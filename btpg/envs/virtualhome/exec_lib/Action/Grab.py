from btpg.envs.virtualhome.exec_lib._base.vh_action import VHAction
import itertools


class Grab(VHAction):
    """Base of the grab actions.

    Left/RightGrab(o, p): take o from the top of surface p (IsOn).
    Left/RightGrabFrom(o, p): take o out of container p (IsIn), which must be open if p is openable.
    Both run as the simulator's single-argument [grab] <o>; the place only refines the planning model.
    """
    can_be_expanded = False
    num_args = 2
    valid_args = list(itertools.product(VHAction.Objects, VHAction.SurfacePlaces))

    def __init__(self, *args):
        super().__init__(*args)
        self.target_obj = self.args[0]

    @property
    def action_class_name(self):
        return Grab.__name__

    @property
    def script_args(self):
        return self.args[:1]

    @classmethod
    def grab_info(cls, hand, obj, place, inside):
        """pre / add / del / cost of grabbing `obj` with `hand` ('Left' or 'Right') from the top of
        surface `place` (inside=False) or out of container `place` (inside=True)."""
        if inside:
            source = f"IsIn({obj},{place})"
            pre = {source}
            if place in cls.CanOpenPlaces:
                pre.add(f"IsOpen({place})")
        else:
            source = f"IsOn({obj},{place})"
            pre = {source}
        pre |= {f"Is{hand}HandEmpty(self)", f"IsNear(self,{place})"}
        if hand == "Left":
            # The simulator grabs with the right hand while it is free.
            pre.add("IsRightHandFull(self)")
        return {
            "pre": pre,
            "add": {f"Is{hand}Holding(self,{obj})", f"Is{hand}HandFull(self)"},
            # Delete only the source location (upstream deletes the object's IsIn/IsOn at every place; an
            # object is at exactly one place in a legal state, so both give the same transitions).
            "del_set": {f"Is{hand}HandEmpty(self)", source},
            "cost": 5,
        }

    @classmethod
    def legacy_grab_info(cls, hand, obj):
        """Support older behavior trees that supply only the object."""
        pre = {f"Is{hand}HandEmpty(self)", f"IsNear(self,{obj})"}
        if hand == "Left":
            pre.add("IsRightHandFull(self)")
        deleted = {f"Is{hand}HandEmpty(self)"}
        deleted.update(f"IsOn({obj},{place})" for place in cls.SurfacePlaces)
        deleted.update(f"IsIn({obj},{place})" for place in cls.CanPutInPlaces)
        return {
            "pre": pre,
            "add": {f"Is{hand}Holding(self,{obj})", f"Is{hand}HandFull(self)"},
            "del_set": deleted,
            "cost": 5,
        }

    def change_condition_set(self):
        self.agent.condition_set |= (self.info["add"])
        self.agent.condition_set -= self.info["del_set"]
