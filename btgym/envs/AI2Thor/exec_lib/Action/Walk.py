from btgym.envs.AI2Thor.exec_lib._base.ATAction import ATAction


class Walk(ATAction):
    can_be_expanded = True
    num_args = 1
    valid_args = ATAction.ALL_OBJECTS

    @classmethod
    def get_info(cls, *arg):
        info = {}
        info["pre"] = {"IsStanding(self)"}
        info["add"] = {f"IsNear(self,{arg[0]})"}
        info["del_set"] = {f"IsNear(self,{p})" for p in cls.ALL_OBJECTS if p != arg[0]}
        info["cost"] = 15
        return info
