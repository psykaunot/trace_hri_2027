import json
from reflect_utils.constants import OBJECTS, _SLICEABLES, RELEVANT_STATES


def get_active_state(key, value):
    if key.startswith("is") and value == True:
        return key[2:]  # Remove the "is" prefix
    return None

def is_gripper_empty(controller):
    """
    Check if the controller is currently holding an object.
    Returns True if holding, False otherwise.
    Checks both standard isPickedUp flag and arm-mode heldObjects.
    """
    for obj in controller.last_event.metadata["objects"]:
        if obj['isPickedUp']:
            return False
    arm_meta = controller.last_event.metadata.get("arm") or {}
    if arm_meta.get("heldObjects"):
        return False
    return True

def get_object_spatial_relationships(objs, obj_id, eps=1e-3):
    """
    Given a list of Ai2Thor object‐metadata dicts (`objs`) and a single
    `obj_id`, return a list of (parent_id, relationship) for that object,
    where relationship is either 'inside' or 'on_top'.
    """
    # Build AABB map: objectId → [min_x, max_x, min_y, max_y, min_z, max_z]
    aabbs = {}
    for o in objs:
        if "axisAlignedBoundingBox" not in o:
            continue
        pts = o["axisAlignedBoundingBox"]["cornerPoints"]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        aabbs[o["objectId"]] = [
            min(xs), max(xs),
            min(ys), max(ys),
            min(zs), max(zs)
        ]

    # Find the target object
    target = next((o for o in objs if o["objectId"] == obj_id), None)
    if not target:
        return []

    child_box = aabbs.get(obj_id)
    parents = target.get("parentReceptacles", [])
    if not child_box or not parents:
        return []

    cx0, cx1, cy0, cy1, cz0, cz1 = child_box
    relationships = []

    for pid in parents:
        pbox = aabbs.get(pid)
        if not pbox:
            # No geometry for parent: default to 'on_top'
            relationships.append((pid, "on_top"))
            continue

        px0, px1, py0, py1, pz0, pz1 = pbox

        # Check "inside": child fully within parent
        if (
            cx0 >= px0 - eps and cx1 <= px1 + eps and
            cz0 >= pz0 - eps and cz1 <= pz1 + eps and
            cy0 >= py0 - eps and cy1 <= py1 + eps
        ):
            relationships.append((pid, "inside"))
        else:
            # Otherwise assume 'on_top'
            relationships.append((pid, "on_top"))

    return relationships


# Example usage:
if __name__ == "__main__":
    with open("step_1.json", "r") as f:
        objects = json.load(f)

    obj_id = "TargetObjectIDHere"
    rels = get_object_spatial_relationships(objects, obj_id)
    for parent_id, relation in rels:
        print(f"{obj_id} → {parent_id} : {relation}")
