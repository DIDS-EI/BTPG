from ai2thor.controller import Controller

controller = Controller(scene="FloorPlan1")
event = controller.last_event

print("=== 可抓取物体 ===")
for obj in event.metadata["objects"]:
    if obj["pickupable"]:
        print(f"  {obj['objectId']}")

print("\n=== 容器 ===")
for obj in event.metadata["objects"]:
    if obj["receptacle"]:
        print(f"  {obj['objectId']}")

print("\n机器人位置:", event.metadata["agent"]["position"])

controller.stop()
print("\nAI2-THOR OK!")
