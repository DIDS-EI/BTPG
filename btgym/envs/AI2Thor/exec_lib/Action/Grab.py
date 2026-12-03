from btgym.envs.AI2Thor.exec_lib._base.ATAction import ATAction


class Grab(ATAction):
    can_be_expanded = True
    num_args = 1
    valid_args = ATAction.PICKUPABLE

    @classmethod
    def get_info(cls, *arg):
        info = {}
        info["pre"] = {"IsHandEmpty(self)", f"IsNear(self,{arg[0]})"}
        info["add"] = {f"IsHolding(self,{arg[0]})"}
        info["del_set"] = {"IsHandEmpty(self)"}
        info["del_set"] |= {f"IsOn({arg[0]},{p})" for p in cls.SURFACES}
        info["del_set"] |= {f"IsIn({arg[0]},{p})" for p in cls.RECEPTACLES}
        info["cost"] = 5
        return info
