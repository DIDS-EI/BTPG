from btgym.behavior_tree.base_nodes import Condition
from btgym.behavior_tree import Status


class ATCondition(Condition):
    """AI2-THOR condition base class: pure predicate-set lookup,
    same convention as RHCondition."""

    can_be_expanded = True
    num_args = 1

    def update(self) -> Status:
        if self.name in self.agent.condition_set:
            return Status.SUCCESS
        else:
            return Status.FAILURE
