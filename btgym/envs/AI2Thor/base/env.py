import os
import time

from btgym.behavior_tree.behavior_libs import ExecBehaviorLibrary
from btgym.agent import Agent
from btgym.utils import ROOT_PATH

from btgym.envs.AI2Thor.scene_utils import (
    resolve_object_map,
    collect_property_sets,
    sync_state_from_metadata,
    parse_script_line,
)


class ATEnv(object):
    """AI2-THOR environment base class (mirrors RobotHow VHTEnv).

    Run under xvfb:  xvfb-run -a python your_script.py
    """

    agent_num = 1
    scene_id = "FloorPlan1"
    render_image = False
    agent_distance = 0.9   # how close the agent teleports to a target object

    def __init__(self, scene=None):
        if scene:
            self.scene_id = scene   # 实例属性覆盖类属性, 其余逻辑不变
        from ai2thor.controller import Controller

        self.controller = Controller(
            scene=self.scene_id,
            renderImage=self.render_image,
            local_executable_path=None,  # use ~/.ai2thor/releases local build
        )
        event = self.controller.last_event

        self.object_map = resolve_object_map(event)          # name -> objectId
        self.prop_sets = collect_property_sets(event)        # PICKUPABLE / OPENABLE / ...

        # fill class-level property sets used by action valid_args
        self._attach_properties()

        self.create_agents()
        self.create_behavior_lib()

        self.agents[0].condition_set = sync_state_from_metadata(event)
        self.start_time = time.time()
        self.time = 0
        self.print_ticks = False

    # ---------- behavior-lib plumbing ----------
    def _attach_properties(self):
        from btgym.envs.AI2Thor.exec_lib._base.ATAction import ATAction
        for key, val in self.prop_sets.items():
            setattr(ATAction, key, val)

    def create_agents(self):
        agent = Agent()
        agent.env = self
        self.agents = [agent]

    def create_behavior_lib(self):
        path = os.path.join(ROOT_PATH, "envs", "AI2Thor", "exec_lib")
        self.behavior_lib = ExecBehaviorLibrary(path)

    # ---------- script execution ----------
    def run_script(self, script, verbose=False, camera_mode=None):
        """Execute VH-style script lines, e.g. ['[Grab] <mug> (1)']."""
        for s in script:
            verb, args = parse_script_line(s)
            self.execute_action(verb, args)

    def execute_action(self, verb, args):
        """Map a parsed (verb, args) to an AI2-THOR controller step."""
        # verb dispatch table (VH verb -> ai2thor action)
        if verb == "walk":
            return self._do_walk(args[0])
        elif verb == "grab":
            return self._do_grab(args[0])
        elif verb == "open":
            return self._do_open(args[0])
        elif verb == "close":
            return self._do_close(args[0])
        elif verb == "switchon":
            return self._do_toggle(args[0], True)
        elif verb == "switchoff":
            return self._do_toggle(args[0], False)
        elif verb == "putin":
            return self._do_put(args[0], args[1], in_container=True)
        elif verb == "put":
            return self._do_put(args[0], args[1], in_container=False)
        else:
            raise ValueError(f"Unknown verb: {verb}")

    # ---------- low-level executor helpers ----------
    def _event(self):
        return self.controller.last_event

    def _sync_state(self):
        self.agents[0].condition_set = sync_state_from_metadata(self._event())

    def _obj_id(self, name):
        if name not in self.object_map:
            raise KeyError(f"Object {name!r} not in scene {self.scene_id}")
        return self.object_map[name]

    def _teleport_near(self, object_id):
        # use GetReachablePositions then pick nearest point to object
        event = self.controller.step(action="GetReachablePositions")
        positions = event.metadata["actionReturn"]
        # object position
        obj = next(o for o in self._event().metadata["objects"] if o["objectId"] == object_id)
        p = obj["position"]
        best, best_d = None, float("inf")
        for pos in positions:
            d = abs(pos["x"] - p["x"]) + abs(pos["z"] - p["z"])
            if d < best_d:
                best, best_d = pos, d
        if best is not None:
            import math
            dx = p["x"] - best["x"]
            dz = p["z"] - best["z"]
            yaw = math.degrees(math.atan2(dx, dz)) % 360.0
            self.controller.step(
                action="TeleportFull",
                position=dict(x=best["x"], y=best["y"], z=best["z"]),
                rotation=dict(x=0, y=yaw, z=0),
                horizon=0,
                standing=True,
                forceAction=True,
            )

    def _do_walk(self, name):
        object_id = self._obj_id(name)
        self._teleport_near(object_id)
        self._sync_state()
        return self._event()

    def _do_grab(self, name):
        object_id = self._obj_id(name)
        self._teleport_near(object_id)
        event = self.controller.step(action="PickupObject", objectId=object_id, forceAction=True)
        if not event.metadata["lastActionSuccess"]:
            raise RuntimeError(f"PickupObject failed: {event.metadata['errorMessage']}")
        self._sync_state()
        return event

    def _do_open(self, name):
        object_id = self._obj_id(name)
        self._teleport_near(object_id)
        event = self.controller.step(action="OpenObject", objectId=object_id, forceAction=True)
        if not event.metadata["lastActionSuccess"]:
            raise RuntimeError(f"OpenObject failed: {event.metadata['errorMessage']}")
        self._sync_state()
        return event

    def _do_close(self, name):
        object_id = self._obj_id(name)
        self._teleport_near(object_id)
        event = self.controller.step(action="CloseObject", objectId=object_id, forceAction=True)
        if not event.metadata["lastActionSuccess"]:
            raise RuntimeError(f"CloseObject failed: {event.metadata['errorMessage']}")
        self._sync_state()
        return event

    def _do_toggle(self, name, on):
        object_id = self._obj_id(name)
        self._teleport_near(object_id)
        action = "ToggleObjectOn" if on else "ToggleObjectOff"
        event = self.controller.step(action=action, objectId=object_id, forceAction=True)
        if not event.metadata["lastActionSuccess"]:
            raise RuntimeError(f"{action} failed: {event.metadata['errorMessage']}")
        self._sync_state()
        return event

    def _do_put(self, obj_name, place_name, in_container=True):
        place_id = self._obj_id(place_name)
        self._teleport_near(place_id)
        # ai2thor 5.0: PutObject(objectId=<receptacle>) drops the held
        # object into/onto the given receptacle.
        event = self.controller.step(
            action="PutObject",
            objectId=place_id,
            forceAction=True,
        )
        if not event.metadata["lastActionSuccess"]:
            raise RuntimeError(f"PutObject failed: {event.metadata['errorMessage']}")
        self._sync_state()
        return event


    # ---------- env loop ----------
    def step(self):
        self.time = time.time() - self.start_time
        for agent in self.agents:
            agent.step()
        return self.task_finished()

    def task_finished(self):
        raise NotImplementedError

    def reset(self):
        self.controller.reset(scene=self.scene_id)
        event = self.controller.last_event
        self.object_map = resolve_object_map(event)
        self.prop_sets = collect_property_sets(event)
        self._attach_properties()
        self.agents[0].condition_set = sync_state_from_metadata(event)
        self.start_time = time.time()
        self.time = 0

    def close(self):
        self.controller.stop()
