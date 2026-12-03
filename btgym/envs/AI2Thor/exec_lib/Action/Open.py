from btgym.envs.AI2Thor.exec_lib._base.ATAction import ATAction


class Open(ATAction):
    can_be_expanded = True
    num_args = 1
    valid_args = ATAction.OPENABLE

    @classmethod
    def get_info(cls, *arg):
        info = {}
        info["pre"] = {f"IsClose({arg[0]})", f"IsNear(self,{arg[0]})"}
        info["add"] = {f"IsOpen({arg[0]})"}
        info["del_set"] = {f"IsClose({arg[0]})"}
        info["cost"] = 3
        return info
