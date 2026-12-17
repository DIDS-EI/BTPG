from btpg.envs.virtualhome.base.vh_env import VHEnv

class VHEnvTest(VHEnv):
    agent_num = 1
    print_ticks = True
    initial_place = "kitchentable"

    def __init__(self):
        super().__init__()


    def reset(self):
        self.load_scenario(4) # 15 18 6  15场景很亮  hard=18
        # self.comm.add_character('Chars/male1')
        # self.comm.add_character('Chars/male1')
        self.comm.add_character('Chars/Female1')
        success, message = self.comm.render_script(
            [f"<char0> [walk] <{self.initial_place}> (1)"],
            find_solution=True,
            skip_animation=True,
        )
        if not success:
            raise RuntimeError(f"Cannot reach VirtualHome starting place {self.initial_place}: {message}")
        # self.comm.add_character('Chars/male6') # micai

    def task_finished(self):
        if {"IsIn(milk,fridge)","IsClosed(fridge)"} <= self.agents[0].condition_set:
            return True
        else:
            return False
