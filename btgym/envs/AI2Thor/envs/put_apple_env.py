from btgym.envs.AI2Thor.base.env import ATEnv


class PutAppleInFridgeEnv(ATEnv):
    """Task: put the apple into the fridge and close the fridge."""
    agent_num = 1
    scene_id = "FloorPlan1"

    def task_finished(self):
        target = {"IsIn(apple,fridge)"}
        return target <= self.agents[0].condition_set
