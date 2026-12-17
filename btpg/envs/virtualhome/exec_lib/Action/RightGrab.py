from btpg.envs.virtualhome.exec_lib._base.vh_action import VHAction
import itertools
from btpg.envs.virtualhome.exec_lib.Action.Grab import Grab


class RightGrab(Grab):
    """Take an object from the top of a surface with the right hand."""
    can_be_expanded = True
    num_args = 2
    valid_args = list(itertools.product(VHAction.Objects, sorted(VHAction.SurfacePlaces)))

    @classmethod
    def get_info(cls, *arg):
        if len(arg) == 1:
            return cls.legacy_grab_info("Right", arg[0])
        return cls.grab_info("Right", arg[0], arg[1], inside=False)
