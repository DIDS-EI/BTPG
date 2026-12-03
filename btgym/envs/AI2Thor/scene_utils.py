import re


def resolve_object_map(event):
    """Build mapping: predicate name (lowercase class) -> objectId.
    objectId 'Mug|+0.87|...' -> 'mug'
    """
    m = {}
    for obj in event.metadata["objects"]:
        cls_name = obj["objectId"].split("|")[0].lower()
        if cls_name not in m:  # keep first occurrence only (duplicate classes, e.g. two Vases)
            m[cls_name] = obj["objectId"]
    return m


def collect_property_sets(event):
    """Collect object property sets from scene metadata.
    Replaces VirtualHome's hand-coded GRABBABLE / OPENABLE / ... sets.
    """
    sets = {
        "PICKUPABLE": set(),
        "OPENABLE": set(),
        "TOGGLEABLE": set(),
        "RECEPTACLES": set(),
        "SURFACES": set(),
    }
    for obj in event.metadata["objects"]:
        name = obj["objectId"].split("|")[0].lower()
        if obj["pickupable"]:
            sets["PICKUPABLE"].add(name)
        if obj["openable"]:
            sets["OPENABLE"].add(name)
        if obj["toggleable"]:
            sets["TOGGLEABLE"].add(name)
        if obj["receptacle"]:
            sets["RECEPTACLES"].add(name)
        # surfaces: receptacle but not openable (CounterTop / Table / ...)
        if obj["receptacle"] and not obj["openable"]:
            sets["SURFACES"].add(name)
    sets["ALL_OBJECTS"] = (
        sets["PICKUPABLE"] | sets["OPENABLE"] | sets["TOGGLEABLE"] | sets["RECEPTACLES"]
    )
    return sets


def sync_state_from_metadata(event):
    """Translate AI2-THOR metadata -> BTGym predicate set (VH vocabulary).
    Single-hand simplification: IsHolding / IsHandEmpty.
    """
    cond = {"IsStanding(self)"}
    holding = None
    for obj in event.metadata["objects"]:
        name = obj["objectId"].split("|")[0].lower()

        # openable state
        if obj["openable"]:
            if obj["isOpen"]:
                cond |= {f"IsOpen({name})"}
            else:
                cond |= {f"IsClose({name})"}

        # toggleable state
        if obj["toggleable"]:
            if obj["isToggled"]:
                cond |= {f"IsSwitchedOn({name})"}
            else:
                cond |= {f"IsSwitchedOff({name})"}

        # containment
        for held_id in (obj.get("receptacleObjectIds") or []):
            held = held_id.split("|")[0].lower()
            cond |= {f"IsIn({held},{name})"}

        # holding (single hand)
        if obj["isPickedUp"]:
            holding = name

    # agent position -> IsNear to the nearest visible object
    # (exclude held objects: the item in hand is always closest and would
    #  otherwise hijack IsNear away from the receptacle we stand next to)
    agent_pos = event.metadata["agent"]["position"]
    nearest, best = None, float("inf")
    for obj in event.metadata["objects"]:
        if not obj["visible"] or obj["isPickedUp"]:
            continue
        p = obj["position"]
        d = abs(p["x"] - agent_pos["x"]) + abs(p["z"] - agent_pos["z"])
        if d < best:
            best, nearest = d, obj
    if nearest is not None and best < 1.5:
        cond |= {f"IsNear(self,{nearest['objectId'].split('|')[0].lower()})"}

    if holding:
        cond |= {f"IsHolding(self,{holding})"}
    else:
        cond |= {"IsHandEmpty(self)"}

    return cond


def parse_script_line(script_str):
    """Parse VH-style script line, e.g. '[Grab] <mug> (1)' or
    '<char0> [PutIn] <apple> (1) <fridge> (1)'.
    Returns (verb_lower, [arg_lower, ...]).
    """
    verb = None
    args = []
    vm = re.search(r"\[\s*(\w+)\s*\]", script_str)
    if vm:
        verb = vm.group(1).lower()
    for am in re.finditer(r"<\s*(\w+)\s*>\s*\(\s*\d+\s*\)", script_str):
        args.append(am.group(1).lower())
    if verb is None:
        raise ValueError(f"Cannot parse script line: {script_str}")
    return verb, args
