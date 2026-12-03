from btgym.envs.AI2Thor.exec_lib._base.ATAction import ATAction


class SwitchOff(ATAction):
    can_be_expanded = True
    num_args = 1
    valid_args = ATAction.TOGGLEABLE

    @classmethod
    def get_info(cls, *arg):
        info = {}
        info["pre"] = {"IsHandEmpty(self)", f"IsNear(self,{arg[0]})", f"IsSwitchedOn({arg[0]})"}
        info["add"] = {f"IsSwitchedOff({arg[0]})"}
        info["del_set"] = {f"IsSwitchedOn({arg[0]})"}
        info["cost"] = 8
        return info
