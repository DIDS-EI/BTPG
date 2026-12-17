from itertools import permutations

from btpg.envs.virtualhome.exec_lib._base.vh_action import VHAction


class Walk(VHAction):
    """Move between two fixed places, with optional Manhattan distance cost."""

    can_be_expanded = True
    num_args = 2
    valid_args = list(permutations(sorted(VHAction.Places), 2))

    def __init__(self, origin, destination):
        super().__init__(origin, destination)
        self.target_obj = destination

    @property
    def script_args(self):
        return self.args[1:]

    @classmethod
    def configure_coordinates(cls, coordinates=None):
        """Set floor-plane coordinates. Missing endpoints use fixed cost."""
        VHAction.PLACE_COORD = {} if coordinates is None else dict(coordinates)

    @classmethod
    def get_info(cls, origin, destination):
        cost = 15
        coordinates = VHAction.PLACE_COORD
        if origin in coordinates and destination in coordinates:
            ox, oy = coordinates[origin]
            dx, dy = coordinates[destination]
            cost = abs(ox - dx) + abs(oy - dy)
        return {
            "pre": {"IsStanding(self)", f"IsNear(self,{origin})"},
            "add": {f"IsNear(self,{destination})"},
            "del_set": {f"IsNear(self,{origin})"},
            "cost": cost,
        }

    def change_condition_set(self):
        self.agent.condition_set |= self.info["add"]
        self.agent.condition_set -= self.info["del_set"]
