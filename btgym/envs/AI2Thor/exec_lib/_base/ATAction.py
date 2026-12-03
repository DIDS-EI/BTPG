from btgym.behavior_tree.base_nodes import Action
from btgym.behavior_tree import Status


class ATAction(Action):
    """AI2-THOR action base class.

    Property sets (PICKUPABLE / OPENABLE / ...) are attached dynamically
    by ATEnv._attach_properties() from scene metadata.
    """

    can_be_expanded = True
    num_args = 1

    # filled at runtime by ATEnv:
    PICKUPABLE = set()
    OPENABLE = set()
    TOGGLEABLE = set()
    RECEPTACLES = set()
    SURFACES = set()
    ALL_OBJECTS = set()

    def update(self) -> Status:
        verb = self.__class__.__name__.lower()
        try:
            self.agent.env.execute_action(verb, list(self.args))
        except (RuntimeError, KeyError, ValueError) as e:
            print(f"[ATAction] {self.name} failed: {e}")
            return Status.FAILURE
        self.change_condition_set()
        return Status.RUNNING

    def change_condition_set(self):
        self.agent.condition_set |= self.info["add"]
        self.agent.condition_set -= self.info["del_set"]
