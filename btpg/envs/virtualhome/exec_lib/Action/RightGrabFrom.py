from btpg.envs.virtualhome.exec_lib._base.vh_action import VHAction
import itertools
from btpg.envs.virtualhome.exec_lib.Action.Grab import Grab


class RightGrabFrom(Grab):
    """Take an object from inside a container."""
    can_be_expanded = True
    num_args = 2
    valid_args = list(itertools.product(VHAction.Objects, sorted(VHAction.CanPutInPlaces)))

    @classmethod
    def get_info(cls, *arg):
        obj, place = arg
        # Older trees used GrabFrom for surface-only locations as well.
        return cls.grab_info("Right", obj, place, inside=place in cls.CanPutInPlaces)
