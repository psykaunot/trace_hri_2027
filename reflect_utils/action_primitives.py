import math
import os
import time
import numpy as np
from tqdm import tqdm

from reflect_utils import task_utils
from reflect_utils.constants import *
from reflect_utils.task_utils import save_data
from thor_utils.world_model_utils import is_gripper_empty
from utils.global_constants import BREAK_ON_DROP, BREAK_ON_DROP_OBJECTS


def _arm_mode():
    return os.environ.get('ARM_AGENT', '0') == '1'


########## These are high-level Thor APIs meant for easy setup of failure scenarios ###############
def spawn_object_over_receptacle(taskUtil, src_obj_type, receptacle_type):
    src_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                   obj["objectType"] == src_obj_type)
    target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                      obj["objectType"] == receptacle_type)
    e = taskUtil.controller.step(
        action="GetSpawnCoordinatesAboveReceptacle",
        objectId=target_obj["objectId"],
        anywhere=True
    )
    error = did_action_fail(e)
    if error is not None:
        return error
    spawn_coords = e.metadata["actionReturn"]

    for pos in tqdm(spawn_coords):
        e=taskUtil.controller.step(
            action="PlaceObjectAtPoint",
            objectId=src_obj["objectId"],
            position=pos
        )
        error = did_action_fail(e)
        if not error:
            break
    if error is not None:
        return error
    taskUtil.controller.step(action="Done")
    return "Success"

def spwan_object_in_path(taskUtil, blocking_object_type, path_src_obj_type, path_dest_obj_type):
    path_src_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                        obj["objectType"] == path_src_obj_type)
    path_dest_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                         obj["objectType"] == path_dest_obj_type)
    blocking_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                        obj["objectType"] == blocking_object_type)

    path_src_pos = task_utils.closest_position(path_src_obj["position"], taskUtil.reachable_positions)
    print(path_src_pos, path_src_obj["position"])
    path_src_pos_val = [path_src_pos["x"], path_src_pos["z"]]
    path_dest_pos = task_utils.closest_position(path_dest_obj["position"], taskUtil.reachable_positions)
    print(path_dest_pos, path_dest_obj["position"])
    path_dest_pos_val = [path_dest_pos["x"], path_dest_pos["z"]]

    # get an approximate path with a large distance threshold
    src,target = pos2d_to_grid_indices(path_src_pos_val,path_dest_pos_val,taskUtil,dist_thres=1)
    print(src,target)
    print(taskUtil.grid[src[0], src[1]])
    gird_target = taskUtil.grid[target[0], target[1]]
    print(gird_target)

    path = task_utils.findPath(taskUtil.grid, x=src[0], y=src[1], target_pos=target,
                               reachable_points=taskUtil.reachable_points, dont_check_reachable=True)
    print(path)
    path.reverse()
    print("[WARN] Attempting to spawn blocking object on the path...")
    #path.reverse()

    # now a spawn coordinate in the path
    for p in tqdm(path):
        x = taskUtil.grid[p.x, p.y][0]
        z = taskUtil.grid[p.x, p.y][1]
        y = path_dest_obj["position"]['y']
        print(x, y, z)
        e = taskUtil.controller.step(
            action="PlaceObjectAtPoint",
            objectId=blocking_obj["objectId"],
            position= dict(x=x, y=y, z=z)
        )
        error = did_action_fail(e)
        if not error:
            print("[INFO] Blocking object spawned successfully at position:", [x, y, z])
            taskUtil.controller.step(action="Done")
            time.sleep(0.5)
            return "Success"
    return None

def spawn_object_at(taskUtil, blocking_object_type, x, z):
    """
    First use navigation to find a position close to the target position
    then use PlaceObjectAtPoint to place the object at the target position
    :param taskUtil:
    :param blocking_object_type:
    :param x:
    :param z:
    :return:
    """
    print("[WARN] Attempting to spawn blocking object")
    blk_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                     obj["objectType"] == blocking_object_type)
    e = taskUtil.controller.step(
        action="PlaceObjectAtPoint",
        objectId=blk_obj["objectId"],
        position=dict(x=x, y=0.2, z=z)
    )
    error = did_action_fail(e)
    if error:
        print("[ERROR] Failed to spawn blocking object at position:", [x, 0.2, z])
        exit()
    else:
        return "Success"


def spawn_object_near_receptacle(taskUtil, blocking_object_type, target_obj_type):
    blk_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                   obj["objectType"] == blocking_object_type)
    target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                      obj["objectType"] == target_obj_type)
    target_pos = target_obj["position"]

    # get the receptacle of the target object first 
    target_receptacle = target_obj["parentReceptacles"][0]

    # get the spawn coordinates above the target receptacle
    e = taskUtil.controller.step(
        action="GetSpawnCoordinatesAboveReceptacle",
        objectId=target_receptacle,
        anywhere=True
    )
    #print(blk_obj["axisAlignedBoundingBox"]["size"])

    # now find the spawn coordinate that is closest in 2D to the target object position
    closest_positions = task_utils.get_sorted_positions(target_pos, e.metadata["actionReturn"])

    error = did_action_fail(e)
    if error is not None:
        return error
    print("[WARN] Attempting to spawn blocking object...")
    for pos in tqdm(closest_positions):
        e = taskUtil.controller.step(
            action="PlaceObjectAtPoint",
            objectId=blk_obj["objectId"],
            position=pos
        )
        error = did_action_fail(e)
        if error is None:
            print("[INFO] Blocking object spawned successfully at position:", pos)
            break
    if error is not None:
        return error
    taskUtil.controller.step(action="Done")
    return "Success"
################################### High-level APIs should end here #########################

########################## New low-level action primitives #############################à

def directional_push(taskUtil, obj_type, moveMagnitude, pushAngle, fail_execution=False, replan=False):
    print(f"[INFO] Execute action: Pushing {obj_type} with moveMagnitude={moveMagnitude}, pushAngle={pushAngle}")
    target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                      obj["objectType"] == obj_type)

    # TODO refactor to take direction and compute pushAngle
    e = taskUtil.controller.step(
        action="DirectionalPush",
        objectId=target_obj["objectId"],
        moveMagnitude=moveMagnitude,
        pushAngle=pushAngle # todo: change to args
    )
    save_data(taskUtil,e,replan=replan)
    error = did_action_fail(e)
    if error is not None:
        return error
    # Now look at the object to verify it was pushed correctly
    robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
    target_obj_current_intstance = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                                  obj["objectId"] == target_obj["objectId"])
    look_at(taskUtil,target_pos=target_obj_current_intstance["position"], robot_pos=robot_pos, replan=replan)

    # verify that the object is still on the same receptacle
    if target_obj_current_intstance['parentReceptacles'] is not None:
        if target_obj_current_intstance['parentReceptacles'][0] != target_obj['parentReceptacles'][0]:
            err_msg = (f"{obj_type} was pushed off the receptacle. "
                       f"Previous receptacle: {target_obj['parentReceptacles'][0]}, "
                       f"Current receptacle: {target_obj_current_intstance['parentReceptacles'][0]}")
            print("[ERROR]", err_msg)
            return err_msg
    taskUtil.controller.step(action="Done")
    save_data(taskUtil,e,replan=replan)
    return None

def pull_obj(taskUtil, obj_type,replan=False):
    print(f"[INFO] Execute action: Pull object: {obj_type}")
    target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                      obj["objectType"] == obj_type)

    e = taskUtil.controller.step(
        action="PullObject",
        objectId=target_obj["objectId"],
        moveMagnitude=150,
        forceAction=False
    )
    save_data(taskUtil,e)
    error = did_action_fail(e)
    if error is not None:
        return error
    # Now look at the object to verify it was pulled correctly
    robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
    target_obj_current_intstance = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if
                                  obj["objectId"] == target_obj["objectId"])
    look_at(taskUtil,target_pos=target_obj_current_intstance["position"], robot_pos=robot_pos, replan=replan)

    # verify that the object is still on the same receptacle
    if target_obj_current_intstance['parentReceptacles'] is not None:
        if target_obj_current_intstance['parentReceptacles'][0] != target_obj['parentReceptacles'][0]:
            err_msg = (f"{obj_type} was pulled off the receptacle. "
                       f"Previous receptacle: {target_obj['parentReceptacles'][0]}, "
                       f"Current receptacle: {target_obj_current_intstance['parentReceptacles'][0]}")
            print("[ERROR]", err_msg)
            return err_msg
    taskUtil.controller.step(action="Done")
    save_data(taskUtil,e,replan=replan)
    return None

def crouch(taskUtil, replan=False):
    print(f"[INFO] Execute action: Crouch")
    e = taskUtil.controller.step(
        action="Crouch"
    )
    error = did_action_fail(e)
    if error is not None:
        return error
    taskUtil.controller.step(action="Done")
    save_data(taskUtil,e,replan=replan)
    return None

def stand(taskUtil, replan=False):
    print(f"[INFO] Execute action: Stand")
    e = taskUtil.controller.step(
        action="Stand"
    )
    error = did_action_fail(e)
    if error is not None:
        return error
    taskUtil.controller.step(action="Done")
    print(e.metadata['agent']['isStanding'])
    if not e.metadata['agent']['isStanding']:
        print("[ERROR] Stand action failed, agent is still crouching")
        exit()
    save_data(taskUtil,e,replan=replan)
    return None

################################### Low-level APIs should end here #########################


def did_action_fail(e):
    last_action_success = e.metadata['lastActionSuccess']
    if not last_action_success:
        error_msg=e.metadata['errorMessage']
        if "Collided with:" in error_msg:
            short_err_msg = error_msg.split('trace:')[0].split('InvalidOperationException:')[1]
        elif 'trace:' in error_msg:
            short_err_msg = error_msg.split('trace:')[0].split(':')[1]
        else:
            short_err_msg = error_msg
        return short_err_msg
    return None

def pos2d_to_grid_indices(src_pos, dest_pos, taskUtil, dist_thres=0.01):
    # calculate taskUtil.grid_index from taskUtil.grid_value
    target_x = None
    target_y = None
    #print(src_pos)
    #print(dest_pos)
    for row in range(taskUtil.grid.shape[0]):
        for col in range(taskUtil.grid.shape[1]):
            grid_pos = [taskUtil.grid[row, col, 0], taskUtil.grid[row, col, 1]]
            if np.linalg.norm(np.array(src_pos) - np.array(grid_pos)) < dist_thres:
                src_x = row
                src_y = col
            if np.linalg.norm(np.array(dest_pos) - np.array(grid_pos)) < dist_thres:
                target_x = row
                target_y = col
    target_pos = [target_x, target_y]
    src_pos_new = [src_x, src_y]
    #print("*** start, goal: ", src_x, src_y, target_pos
    return src_pos_new,target_pos

def handle_collision(taskUtil, replan=False):
    # check if agent is holding an object
    if is_gripper_empty(taskUtil.controller):
        return
    else:
        for obj in taskUtil.controller.last_event.metadata['objects']:
            if obj['isPickedUp']:
                if obj.get('breakable', False):
                    # Do not drop breakable objects: dropping breaks them in AI2-THOR.
                    # Skip this teleport step; navigation continues to the next waypoint.
                    return
                print("[INFO] Agent is holding an object, dropping it")
                drop(taskUtil)
                return


def navigate_to_obj(taskUtil, obj_type, to_drop=False, failure_injection_idx=0, obj_id=None, replan=False, fail_execution=False):
    print("[INFO] Execute action: Navigate to", obj_type)

    standing_state = taskUtil.controller.last_event.metadata['agent']['isStanding']
    path = None
    obj_type_in_sim = obj_type
    if obj_type in NAME_MAP:
        obj_type_in_sim = NAME_MAP[obj_type]
    drop_failure_injected = False

    if taskUtil.chosen_failure == "wrong_perception":
        if obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            obj_type = taskUtil.failure_injection_params['wrong_obj_type']
            obj_type_in_sim = NAME_MAP.get(obj_type, obj_type)

    if fail_execution:
        e = taskUtil.controller.last_event
        task_utils.save_data(taskUtil, e, replan=replan)
        start_frame = taskUtil.counter + 1
        taskUtil.nav_actions[(start_frame, start_frame)] = 'Move to ' + obj_type_in_sim.lower()
        return False

    if obj_id is not None:
        obj = next((obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectId"] == obj_id), None)
        if obj is None:
            print(f"[ERROR] Object with id {obj_id} not found in scene")
            task_utils.save_data(taskUtil, taskUtil.controller.last_event, replan=replan)
            taskUtil.controller.step(action="Done")
            return f"Object with id {obj_id} not found in scene"
    elif '-' in obj_type:
        obj = None
        for key, val in taskUtil.unity_name_map.items():
            if val == obj_type:
                obj = next((obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["name"] == key), None)
                break
        if obj is None:
            print(f"[ERROR] Object of type {obj_type} not found in scene")
            task_utils.save_data(taskUtil, taskUtil.controller.last_event, replan=replan)
            taskUtil.controller.step(action="Done")
            return f"Object of type {obj_type} not found in scene"
    else:
        obj = next((obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type), None)
        if obj is None:
            print(f"[ERROR] Object of type {obj_type} not found in scene")
            task_utils.save_data(taskUtil, taskUtil.controller.last_event, replan=replan)
            taskUtil.controller.step(action="Done")
            return f"Object of type {obj_type} not found in scene"

    # BFS path computation — runs for all lookup branches
    closest_pos = task_utils.closest_position(obj["position"], taskUtil.reachable_positions)
    robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
    target_pos_val = [closest_pos['x'], closest_pos['z']]
    robot_pos_val = [robot_pos['x'], robot_pos['z']]
    src, target = pos2d_to_grid_indices(robot_pos_val, target_pos_val, taskUtil)
    path = task_utils.findPath(taskUtil.grid, x=src[0], y=src[1], target_pos=target,
                               reachable_points=taskUtil.reachable_points)


    if not path:
        print("[ERROR] No valid path is found from robot to target object")
        task_utils.save_data(taskUtil, taskUtil.controller.last_event, replan=replan)
        taskUtil.controller.step(action="Done")
        return "No valid path is found from robot to target object"

    # Adding a random drift when carrying an object
    #if is_gripper_empty(taskUtil.controller):
    start_frame = taskUtil.counter + 1
    print(path)

    # Capture ARM held objects before retraction to detect physics drops (Bug B).
    _arm_pre_held = set()
    if _arm_mode():
        _arm_pre_held = set(
            (taskUtil.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
        )

    # Arm mode: retract arm before navigating.
    # Strategy: raise shoulder first, then IK-fold the grasper away from obstacles.
    # Obstacle detection picks the retraction direction; fallbacks tried on failure.
    if _arm_mode():
        _nav_meta = taskUtil.controller.last_event.metadata["agent"]
        _ap = _nav_meta["position"]
        _yaw_r = math.radians(_nav_meta["rotation"]["y"])
        _fwd_x = math.sin(_yaw_r)
        _fwd_z = math.cos(_yaw_r)

        # Detect objects at arm height (agent_y-0.1 to agent_y+0.7) within 0.85 m.
        # If any are ahead, fold the arm backward to clear them.
        _obstacle_ahead = False
        for _obj in taskUtil.controller.last_event.metadata["objects"]:
            if _obj.get("isPickedUp"):
                continue
            _op = _obj["position"]
            _hdist = math.sqrt((_op["x"] - _ap["x"]) ** 2 + (_op["z"] - _ap["z"]) ** 2)
            if _hdist < 0.85 and (_ap["y"] - 0.1) <= _op["y"] <= (_ap["y"] + 0.7):
                _dot = (_op["x"] - _ap["x"]) * _fwd_x + (_op["z"] - _ap["z"]) * _fwd_z
                if _dot > 0:
                    _obstacle_ahead = True
                    break

        _ap = taskUtil.controller.last_event.metadata["agent"]["position"]

        # Step 1: pull the grasper inward (armBase z=0) before raising the base.
        # This clears the counter edge so MoveArmBase can then rise without collision.
        _e_arm = taskUtil.controller.step(
            action="MoveArm",
            position={"x": 0, "y": 0, "z": 0},
            coordinateSpace="armBase",
            speed=1,
            returnToStart=False
        )
        if not _e_arm.metadata.get("lastActionSuccess", False):
            print("[ARM] MoveArm pull-in failed")

        # Step 2: raise the shoulder mount as high as possible.
        _e_base = taskUtil.controller.step(action="MoveArmBase", y=0.7, speed=1)
        if not _e_base.metadata.get("lastActionSuccess", False):
            print("[ARM] MoveArmBase y=0.7 failed")

        _ap = taskUtil.controller.last_event.metadata["agent"]["position"]

        # Step 3: choose IK target — backward if obstacle is ahead, else straight up.
        if _obstacle_ahead:
            _tx = _ap["x"] - 0.15 * _fwd_x
            _tz = _ap["z"] - 0.15 * _fwd_z
            print("[ARM] Obstacle ahead — folding arm backward")
        else:
            _tx, _tz = _ap["x"], _ap["z"]

        _e_arm = taskUtil.controller.step(
            action="MoveArm",
            position={"x": _tx, "y": _ap["y"] + 0.55, "z": _tz},
            coordinateSpace="world",
            speed=1,
            returnToStart=False
        )

        # Step 4: if chosen target failed, always try straight-up as final fallback.
        if not _e_arm.metadata.get("lastActionSuccess", False):
            print("[ARM] MoveArm retraction failed — trying straight-up fallback")
            _e_arm = taskUtil.controller.step(
                action="MoveArm",
                position={"x": _ap["x"], "y": _ap["y"] + 0.55, "z": _ap["z"]},
                coordinateSpace="world",
                speed=1,
                returnToStart=False
            )
            if not _e_arm.metadata.get("lastActionSuccess", False):
                print("[ARM] All retraction attempts failed — forceAction fallback active")

    # Check if held objects were dropped during arm retraction.
    if _arm_pre_held:
        _arm_post_held = set(
            (taskUtil.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
        )
        _arm_dropped = _arm_pre_held - _arm_post_held
        if _arm_dropped:
            _dropped_types = {_oid.split("|")[0] for _oid in _arm_dropped}
            print(f"[ARM-NAV] Object dropped during arm retraction: {_dropped_types}")
            return f"Dropped {next(iter(_dropped_types))} during navigation arm retraction"

    _display_updater = getattr(taskUtil, '_display_updater', None)
    _agent_meta = taskUtil.controller.last_event.metadata["agent"]
    _prev_x = _agent_meta["position"]["x"]
    _prev_z = _agent_meta["position"]["z"]
    _prev_yaw = _agent_meta["rotation"]["y"]

    _nav_y = _agent_meta["position"]["y"]

    for p in path:
        x = taskUtil.grid[p.x,p.y][0]
        z = taskUtil.grid[p.x,p.y][1]
        y = _nav_y

        # Face the direction of travel so the robot doesn't slide sideways
        dx = x - _prev_x
        dz = z - _prev_z
        nav_yaw = math.degrees(math.atan2(dx, dz)) % 360 if (abs(dx) > 0.001 or abs(dz) > 0.001) else _prev_yaw
        _prev_x, _prev_z, _prev_yaw = x, z, nav_yaw

        teleport_kwargs = dict(
            action="Teleport",
            position=dict(x=x, y=y, z=z),
            rotation=dict(x=0, y=nav_yaw, z=0),
            forceAction=False,
            standing=standing_state,
        )

        e = taskUtil.controller.step(**teleport_kwargs)
        error = did_action_fail(e)
        if error:
            print(error, x, y, z)
            if "Collided with: Floor" not in error and "out of the range" not in error:
                handle_collision(taskUtil, replan=replan)
        task_utils.save_data(taskUtil, e, replan=replan,
                             save_metadata=False, summarize=False)  # nav sub-step: no LLM summary
        taskUtil.controller.step(action="Done")
        if _display_updater:
            _display_updater()
        # Check for ARM mode physics drop during teleport.
        if _arm_pre_held:
            _mid_held = set(
                (taskUtil.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
            )
            _mid_dropped = _arm_pre_held - _mid_held
            if _mid_dropped:
                _dropped_types = {_oid.split("|")[0] for _oid in _mid_dropped}
                print(f"[ARM-NAV] Object dropped during navigation teleport: {_dropped_types}")
                return f"Dropped {next(iter(_dropped_types))} during navigation"
        if not error:
            time.sleep(0.2)
            continue
        if "actively clipping" in error:
            # Arm clip during navigation: force teleport (arm phases through geometry).
            # This is acceptable since Teleport is already physically unrealistic.
            _ftk = dict(
                action="Teleport",
                position=dict(x=x, y=y, z=z),
                forceAction=True,
                standing=standing_state,
            )
            if _arm_mode():
                _ftk["rotation"] = dict(x=0, y=nav_yaw, z=0)
            taskUtil.controller.step(**_ftk)
            if _display_updater:
                _display_updater()
            time.sleep(0.2)
            continue
        if "Collided with" in error:
            if "Collided with: Floor" in error:
                 # Ignore floor collision error
                e = taskUtil.controller.step(
                    action="Teleport",
                    position=dict(x=x, y=y, z=z),
                    forceAction=True,
                    # horizon=30,
                    standing=standing_state
                )
                time.sleep(0.2)
            else:
                return error
        # dropping injection (old reflect_wrapper path: requires to_drop=True)
        obj_in_hand = False
        for o in taskUtil.controller.last_event.metadata['objects']:
            if o['isPickedUp'] == True:
                obj_in_hand = True
                break
        add_failure = np.random.uniform()
        if not taskUtil.failure_added and taskUtil.chosen_failure == 'drop' and obj_in_hand and add_failure > 0.5 and to_drop:
            # drop action primitive
            print("injected drop at step", taskUtil.counter)
            drop(taskUtil, failure_injection_idx)
            drop_failure_injected = True
    robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
    look_at(taskUtil, target_pos=obj["position"], robot_pos=robot_pos, replan=replan)
    end_frame = taskUtil.counter
    taskUtil.nav_actions[(start_frame, end_frame)] = 'Move to ' + obj_type_in_sim.lower()
    taskUtil.controller.step(action="Done")
    # Drop injection for new pipeline: fires when navigating to the configured target while holding something
    _drop_target = (getattr(taskUtil, 'failure_injection_params', None) or {}).get('drop_during_nav', '')
    if (taskUtil.chosen_failure == 'drop' and not taskUtil.failure_added
            and _drop_target and obj_type_in_sim == _drop_target):
        _arm_held_ids = (taskUtil.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
        _std_held = any(o['isPickedUp'] for o in taskUtil.controller.last_event.metadata['objects'])
        if _std_held or _arm_held_ids:
            print(f"[DROP] Injecting drop during navigate_to_obj({obj_type_in_sim})")
            taskUtil.failure_added = True
            drop(taskUtil, failure_injection_idx)
    if to_drop:
        return drop_failure_injected
    else:
        return None


def pick_up(taskUtil, obj_type, fail_execution=False, replan=False):
    print("[INFO] Execute action: Picking up", obj_type)
    obj_type_in_sim = obj_type
    if obj_type in NAME_MAP:
        obj_type_in_sim = NAME_MAP[obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            obj_type = taskUtil.failure_injection_params['wrong_obj_type']
            obj_type_in_sim = NAME_MAP.get(obj_type, obj_type)

    # if the Sliced/Cracked object does not exist, then pick up the original object
    # if the original object does not exist, then pick up the Sliced/Cracked object
    obj_types = sorted([obj["objectType"] for obj in taskUtil.controller.last_event.metadata["objects"]])
    if obj_type in OBJ_UNSLICED_MAP:
        obj_unsliced_type = OBJ_UNSLICED_MAP[obj_type]
        if obj_unsliced_type in obj_types and obj_type not in obj_types:
            obj_type = obj_unsliced_type
    elif obj_type in OBJ_SLICED_MAP:
        obj_sliced_type = OBJ_SLICED_MAP[obj_type]
        if obj_sliced_type in obj_types:
            obj_type = obj_sliced_type

    # If the robot is already holding the target object type, skip the pickup.
    _e_check = taskUtil.controller.last_event
    if _arm_mode():
        _arm_held = (taskUtil.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
        _already_held = any(_h.split("|")[0] == obj_type for _h in _arm_held)
    else:
        _already_held = any(
            o["objectType"] == obj_type and o.get("isPickedUp")
            for o in _e_check.metadata["objects"]
        )
    if _already_held:
        print(f"[PICK] already holding {obj_type} — skipping pickup")
        task_utils.save_data(taskUtil, _e_check, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Pick up " + obj_type_in_sim.lower()
        return

    e = taskUtil.controller.last_event
    objs = [obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type]

    # thor specific - to avoid picking up the largest slice (e.g. Lettuce_6_Slice_8 is smallest and Lettuce_6_Slice_1 is the largest)
    if 'LettuceSliced' in obj_type or 'AppleSliced' in obj_type:
        objs = sorted(objs, key=lambda x: int(x['name'].split('_')[-1])*-1)
    if 'PotatoSliced' in obj_type:
        objs = objs[2:]
    if 'TomatoSliced' in obj_type:
        objs = objs[4:]
    if "EggCracked" in obj_type:
        objs = ""

    if fail_execution == True or len(objs) == 0:
        if len(objs) == 0:
            print("Cannot find the target object to pick up")
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Pick up " + obj_type_in_sim.lower()
        return

    # if navigation is required
    if not objs[0]['visible'] and objs[0]['objectType'] not in taskUtil.objs_w_unk_loc:
        error = navigate_to_obj(taskUtil, objs[0]['objectType'], replan=replan)

    if (taskUtil.chosen_failure == 'blocking' and taskUtil.failure_injection_params['src_obj_type'] == obj_type) \
        and task_utils.obj_is_blocked(taskUtil, obj_type) or (taskUtil.chosen_failure == "drop" and taskUtil.failure_added is True and replan is False):
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Pick up " + obj_type_in_sim.lower()
        return

    # If the target object is inside a closed container, open it before attempting pickup.
    # This handles cases where the plan does not include an explicit open_obj step (Tasks 9, 14).
    _closed_container_types = {"Cabinet", "Fridge", "Drawer"}
    _fresh_objs = [o for o in taskUtil.controller.last_event.metadata["objects"] if o["objectType"] == obj_type]
    if _fresh_objs:
        for _pr_id in (_fresh_objs[0].get("parentReceptacles") or []):
            _pr_type = _pr_id.split("|")[0]
            if _pr_type in _closed_container_types:
                _pr_meta = next(
                    (o for o in taskUtil.controller.last_event.metadata["objects"]
                     if o["objectId"] == _pr_id and not o.get("isOpen", True)),
                    None
                )
                if _pr_meta is not None:
                    print(f"[PICK] {obj_type} is in closed {_pr_type} — auto-opening")
                    open_obj(taskUtil, _pr_type, replan=replan)
                    break

    for obj in objs:
        obj_id = obj['objectId']
        obj_pos = obj['position']
        # look at object
        robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
        look_at(taskUtil, target_pos=obj_pos, robot_pos=robot_pos, replan=replan)
        if _arm_mode():
            # Target just above the object's top surface so the arm descends from above.
            # MoveArm positions the hand sphere CENTER; targeting obj_pos (center) clips
            # the arm geometry through the bottom half of the mesh. Using top_surface+3cm
            # keeps sphere overlap with the object while the arm stays above it.
            # Target object center. Empirically: top-surface offset (center+half_h) causes
            # MORE Z overshoot in IK (~0.36m) than center (~0.17m). With radius=0.25m the
            # center-target sphere covers the pot; top-surface does not.
            grasp_pos = obj_pos
            # Enlarge sphere to tolerate IK imprecision (~0.17m Z overshoot on center target).
            taskUtil.controller.step(action="SetHandSphereRadius", radius=0.25)
            _e_ma = taskUtil.controller.step(action="MoveArm", position=grasp_pos, coordinateSpace="world", speed=1, returnToStart=False)
            print(f"[ARM-PICK] MoveArm direct ok={_e_ma.metadata['lastActionSuccess']} grasp={grasp_pos}")
            _arm_meta = _e_ma.metadata.get("arm", {})
            print(f"[ARM-PICK] handSphereCenter={_arm_meta.get('handSphereCenter')} radius={_arm_meta.get('handSphereRadius')} pickable={_arm_meta.get('pickableObjects', [])}")
            # objectIdCandidates restricts pickup to the target; objectId is iTHOR-only and
            # must NOT be used in arm mode (raises InvalidOperationException).
            e = taskUtil.controller.step(action="PickupObject", objectIdCandidates=[obj_id])
            print(f"[ARM-PICK] PickupObject ok={e.metadata['lastActionSuccess']} err={e.metadata.get('errorMessage','')[:60]}")
            if not e.metadata['lastActionSuccess']:
                # forceAction is invalid with objectIdCandidates; fall back to bare PickupObject
                # (picks anything in sphere — objectIdCandidates already filtered the sphere).
                print(f"[ARM-PICK] fallback bare PickupObject (sphere radius={_arm_meta.get('handSphereRadius')})")
                e = taskUtil.controller.step(action="PickupObject")
                print(f"[ARM-PICK] fallback ok={e.metadata['lastActionSuccess']} err={e.metadata.get('errorMessage','')[:60]}")
            # Restore default sphere radius.
            taskUtil.controller.step(action="SetHandSphereRadius", radius=0.06)
            _arm_held = (e.metadata.get("arm") or {}).get("heldObjects", [])
            print(f"[ARM-PICK] arm heldObjects={_arm_held}")
        else:
            # Re-check: robot may have picked up the target during navigation.
            _held_now = [o for o in taskUtil.controller.last_event.metadata["objects"]
                         if o["objectType"] == obj_type and o.get("isPickedUp")]
            if _held_now:
                print(f"[PICK] already holding {obj_type} after navigation — skipping PickupObject")
                e = taskUtil.controller.last_event
            else:
                e = taskUtil.controller.step(
                    action="PickupObject",
                    objectId=obj_id,
                    forceAction=False,
                    manualInteract=False
                )
        error = did_action_fail(e)
        if error is not None:
            return error
        #print("PickUpObject: ", e)
        if replan:
            reasoning_info = taskUtil.get_reasoning_json()
            if 'drop' in reasoning_info['pred_failure_reason'] and reasoning_info['gt_failure_step'] in reasoning_info['pred_failure_step']:
                e = taskUtil.controller.step(
                    action="PickupObject",
                    objectId=obj_id,
                    forceAction=True,
                    manualInteract=False
                )
                #print("PickUpDroppedObject: ", e)
            if e.metadata['lastActionSuccess']:
                break
    task_utils.save_data(taskUtil, e, replan=replan)
    taskUtil.interact_actions[taskUtil.counter] = "Pick up " + obj_type_in_sim.lower()
    taskUtil.controller.step(action="Done")
    time.sleep(0.5)


def put_in(taskUtil, src_obj_type, target_obj_type, fail_execution=False, replan=False):
    print(f"[INFO] Execute action: Putting {src_obj_type} in {target_obj_type}")
    src_obj_type_in_sim = src_obj_type
    if src_obj_type in NAME_MAP:
        src_obj_type_in_sim= NAME_MAP[src_obj_type]
    target_obj_type_in_sim = target_obj_type
    if target_obj_type in NAME_MAP:
        target_obj_type_in_sim = NAME_MAP[target_obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if src_obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            src_obj_type = taskUtil.failure_injection_params['wrong_obj_type']
            src_obj_type_in_sim = NAME_MAP.get(src_obj_type, src_obj_type)
        elif target_obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            target_obj_type = taskUtil.failure_injection_params['wrong_obj_type']
            target_obj_type_in_sim = NAME_MAP.get(target_obj_type, target_obj_type)

    src_obj = None
    for obj in taskUtil.controller.last_event.metadata["objects"]:
        if obj['isPickedUp']:
            src_obj = obj
            break
    if src_obj is None and _arm_mode():
        # In arm mode isPickedUp is not set; resolve via arm.heldObjects
        arm_held = (taskUtil.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
        _pickupable = {obj['objectId']: obj for obj in taskUtil.controller.last_event.metadata["objects"]
                       if obj.get('pickupable', False)}
        for oid in arm_held:
            if oid in _pickupable:
                src_obj = _pickupable[oid]
                break
    if src_obj is None:
        return "[ERROR] The robot is not holding anything"
    elif src_obj['objectType'] != src_obj_type:
        return f"[ERROR] The robot is not holding {src_obj_type}"
    else:
        print("The robot is holding:", src_obj['objectId'], src_obj['objectType'])

    if (taskUtil.chosen_failure == 'occupied'
            and taskUtil.failure_injection_params is not None
            and target_obj_type == taskUtil.failure_injection_params.get('target_obj_type')):
        print(f"[OCCUPIED] {target_obj_type} is already occupied — put_in blocked.")
        e = taskUtil.controller.last_event
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Put " + src_obj_type_in_sim.lower() + " inside " + target_obj_type_in_sim.lower()
        return "[ERROR] Cannot place object: receptacle is already occupied"

    if fail_execution or src_obj is None:
        e = taskUtil.controller.last_event
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Put " + src_obj_type_in_sim.lower() + " inside " + target_obj_type_in_sim.lower()
        return None

    # thor-specific, put in sink sometimes does not work as expected
    if target_obj_type == 'Sink':
        target_obj_type = 'SinkBasin'

    #if there are multiple instances
    found_obj = False
    for obj_unity_name, v in taskUtil.unity_name_map.items():
        if v == target_obj_type:
            target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["name"] == obj_unity_name)
            found_obj = True
            break
    if not found_obj:
        target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == target_obj_type)
    target_obj_id = target_obj['objectId']
    target_obj_pos = target_obj['position']

    # if navigation is required — in arm mode always navigate close regardless of visibility
    if _arm_mode() or (not target_obj['visible'] and target_obj['objectType'] not in taskUtil.objs_w_unk_loc):
        navigate_to_obj(taskUtil, target_obj['objectType'], obj_id=target_obj['objectId'], replan=replan)
        # Re-fetch object after navigation (position/visibility may have changed)
        target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectId"] == target_obj_id)
        target_obj_pos = target_obj['position']

    # look at object
    robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
    look_at(taskUtil, target_pos=target_obj_pos, robot_pos=robot_pos, replan=replan)

    # can only put one object in microwave
    if target_obj_type == 'Microwave' and len(target_obj['receptacleObjectIds']) > 0:
        print("[ERROR] Microwave already contains an object: ", target_obj['receptacleObjectIds'])
        e = taskUtil.controller.last_event
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Put " + src_obj_type_in_sim.lower() + " inside " + target_obj_type_in_sim.lower()
        return "[ERROR] Cannot place object: receptacle is already occupied"

    if _arm_mode():
        # ManipulaTHOR canonical placement: move arm to interior position then release.
        # PutObject is NOT in the arm action space; MoveArm+ReleaseObject is the correct path.
        robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
        print(f"[ARM-PUT] robot pos={robot_pos} target={target_obj_type} target_pos={target_obj_pos}")
        _e_ma = taskUtil.controller.step(action="MoveArm", position=target_obj_pos, coordinateSpace="world", speed=1, returnToStart=False)
        print(f"[ARM-PUT] MoveArm to interior ok={_e_ma.metadata['lastActionSuccess']} err={_e_ma.metadata.get('errorMessage','')[:80]}")
        _arm_pos = (taskUtil.controller.last_event.metadata.get("arm") or {}).get("handSphereCenter", {})
        print(f"[ARM-PUT] arm tip pos={_arm_pos}")
        e = taskUtil.controller.step(action="ReleaseObject")
        print(f"[ARM-PUT] ReleaseObject ok={e.metadata['lastActionSuccess']} err={e.metadata.get('errorMessage','')[:80]}")
        if not e.metadata['lastActionSuccess']:
            # Fallback: PutObject forceAction as last resort
            print("[ARM-PUT] ReleaseObject failed — fallback PutObject forceAction")
            e = taskUtil.controller.step(action="PutObject", objectId=target_obj_id, forceAction=True, placeStationary=True)
            print(f"[ARM-PUT] PutObject ok={e.metadata['lastActionSuccess']} err={e.metadata.get('errorMessage','')[:80]}")
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.controller.step(action="Done")
        time.sleep(0.5)
    elif target_obj_type == 'Toaster' and target_obj['isToggled']:
        place_obj_in_small_receptacle(taskUtil, target_obj_pos, replan=replan)
    else:
        if src_obj:
            e = taskUtil.controller.step(
                action="PutObject",
                objectId=target_obj_id,
                forceAction=False,
                placeStationary=True
            )
            if e.metadata['lastActionSuccess']:
                task_utils.save_data(taskUtil, e, replan=replan)
                taskUtil.controller.step(action="Done")
                time.sleep(0.5)
            else:
                #todo potential error source
                #print("thor put_obj did not work, trying to place obj in small receptacle primitive")
                errr_msg = did_action_fail(e)
                print(errr_msg)
                if errr_msg is not None:
                    return errr_msg
                if target_obj_type in ["CoffeeMachine", "Microwave"]:
                    task_utils.save_data(taskUtil, e, replan=replan)
                else:
                    place_obj_in_small_receptacle(taskUtil, target_obj_pos, replan=replan)
                    # check if the object is in receptacle
                    target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectId"] == target_obj_id)
                    if src_obj['objectId'] in target_obj['receptacleObjectIds']:
                        #sucess
                        return None
                    else:
                        return errr_msg+ f'. {src_obj_type} might be too large to put in {target_obj_type}'

    taskUtil.interact_actions[taskUtil.counter] = "Put " + src_obj_type_in_sim.lower() + " inside " + target_obj_type_in_sim.lower()
    return None


def put_on(taskUtil, src_obj_type, target_obj_type, fail_execution=False, target_obj_id=None, replan=False):
    print(f"[INFO] Execute action: Putting {src_obj_type} on {target_obj_type}")
    src_obj_type_in_sim = src_obj_type
    if src_obj_type in NAME_MAP:
        src_obj_type_in_sim = NAME_MAP[src_obj_type]
    if taskUtil.chosen_failure == 'ambiguous_plan' and target_obj_type.split("-")[0] == taskUtil.failure_injection_params['ambi_obj_type']:
        target_obj_type_in_sim = target_obj_type.split('-')[0]
        if target_obj_type_in_sim in NAME_MAP:
            target_obj_type_in_sim = NAME_MAP[target_obj_type_in_sim]
    else:
        target_obj_type_in_sim = target_obj_type
        if target_obj_type in NAME_MAP:
            target_obj_type_in_sim = NAME_MAP[target_obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if src_obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            src_obj_type = taskUtil.failure_injection_params['wrong_obj_type']
            src_obj_type_in_sim = NAME_MAP.get(src_obj_type, src_obj_type)
        elif target_obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            target_obj_type = taskUtil.failure_injection_params['wrong_obj_type']
            target_obj_type_in_sim = NAME_MAP.get(target_obj_type, target_obj_type)

    src_obj = None
    for obj in taskUtil.controller.last_event.metadata["objects"]:
        if obj['isPickedUp']:
            src_obj = obj
            break
    if src_obj is None and _arm_mode():
        arm_held = (taskUtil.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
        _pickupable = {obj['objectId']: obj for obj in taskUtil.controller.last_event.metadata["objects"]
                       if obj.get('pickupable', False)}
        for oid in arm_held:
            if oid in _pickupable:
                src_obj = _pickupable[oid]
                break
    if src_obj is None:
        return "[ERROR] The robot is not holding anything"
    elif src_obj['objectType'] != src_obj_type:
        return f"[ERROR] The robot is not holding {src_obj_type}"
    else:
        print("The robot is holding: ", src_obj['objectId'], src_obj['objectType'])

    e = taskUtil.controller.last_event
    if fail_execution or src_obj is None or src_obj['objectType'] != src_obj_type:
        #task_utils.save_data(taskUtil, e, replan=replan) #Commented because it save action before they end
        if target_obj_type_in_sim.lower() == "sink":
            taskUtil.interact_actions[taskUtil.counter] = "Put " + src_obj_type_in_sim.lower() + " inside " + target_obj_type_in_sim.lower()
        else:
            taskUtil.interact_actions[taskUtil.counter] = "Put " + src_obj_type_in_sim.lower() + " on " + target_obj_type_in_sim.lower()
        return

    if target_obj_id is None:
        if "-" in target_obj_type and target_obj_type.split("-")[0] in ['StoveBurner', 'CounterTop']:
            for key, val in taskUtil.unity_name_map.items():
                if val == target_obj_type:
                    target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["name"] == key)
                    break
        else:
            target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == target_obj_type)
    # if the exact object instance is specified
    else:
        target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectId"] == target_obj_id)

    target_obj_id = target_obj['objectId']
    target_obj_pos = target_obj['position']
    if target_obj['objectType'] not in taskUtil.objs_w_unk_loc:
        navigate_to_obj(taskUtil, target_obj['objectType'], replan=replan)

    # look at object
    robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
    look_at(taskUtil, target_pos=target_obj_pos, robot_pos=robot_pos, replan=replan)

    if _arm_mode():
        taskUtil.controller.step(action="MoveArm", position=target_obj_pos, coordinateSpace="world", speed=1, returnToStart=False)
        e = taskUtil.controller.step(action="ReleaseObject")
    else:
        e = taskUtil.controller.step(
            action="PutObject",
            objectId=target_obj_id,
            forceAction=False,
            placeStationary=False #Todo change it to enable non-deterministic placement
        )

        # if not successful, try standing
        if not e.metadata['lastActionSuccess']:
            taskUtil.controller.step(action="Stand")
            e = taskUtil.controller.step(
                action="PutObject",
                objectId=target_obj_id,
                forceAction=False,
                placeStationary=True
            )
            error = did_action_fail(e)
            if error is not None:
                return error
    taskUtil.controller.step(action="Done")

    # print("PutObject: ", e)
    task_utils.save_data(taskUtil, e, replan=replan)

    # if still not successful, try pre-defined primitives
    if not e.metadata['lastActionSuccess']:
        #print("thor put_obj did not work, applying self-defined primitives")
        #todo changed here, too many heuristics
        '''
        if taskUtil.folder_name.split("/")[1] == 'heatPotato-3':
            taskUtil.controller.step(
                action="MoveHeldObjectAhead",
                moveMagnitude=0.4,
                forceVisible=False
            )
            e = taskUtil.controller.step(
                action="DropHandObject",
                forceAction=False
            )
        '''
        if target_obj_type.split("-")[0] == 'CounterTop':
            place_obj_on_large_receptacle(taskUtil, src_obj, target_obj_type, target_obj_id=target_obj_id, replan=replan)
    else:
        new_src_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectId"] == src_obj['objectId'])
        look_at(taskUtil, target_pos=new_src_obj['position'], robot_pos=robot_pos, replan=replan)

    if target_obj_type_in_sim.lower() == "sink":
        taskUtil.interact_actions[taskUtil.counter] = "Put " + src_obj_type_in_sim.lower() + " inside " + target_obj_type_in_sim.lower()
    else:
        taskUtil.interact_actions[taskUtil.counter] = "Put " + src_obj_type_in_sim.lower() + " on " + target_obj_type_in_sim.lower()
    time.sleep(0.5)


def toggle_on(taskUtil, obj_type, fail_execution=False, replan=False):
    print("[INFO] Execute action: Toggling on", obj_type)
    e = taskUtil.controller.last_event
    if taskUtil.chosen_failure == 'ambiguous_plan' and obj_type.split("-")[0] == taskUtil.failure_injection_params['ambi_obj_type']:
        obj_type_in_sim = obj_type.split('-')[0]
        if obj_type_in_sim in NAME_MAP:
            obj_type_in_sim = NAME_MAP[obj_type_in_sim]
    else:
        obj_type_in_sim = obj_type
        if obj_type in NAME_MAP:
            obj_type_in_sim = NAME_MAP[obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            obj_type = taskUtil.failure_injection_params['wrong_obj_type']

    if fail_execution:
        e = taskUtil.controller.last_event
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Toggle on " + obj_type_in_sim.lower()
        return

    if taskUtil.chosen_failure == 'ambiguous_plan' and obj_type.split("-")[0] == taskUtil.failure_injection_params.get('ambi_obj_type'):
        # Deliberately toggle the wrong instance: pick a burner that does NOT have anything on it
        ambi_type = obj_type.split('-')[0]
        all_instances = sorted(
            [o for o in taskUtil.controller.last_event.metadata["objects"] if o["objectType"] == ambi_type],
            key=lambda o: o["objectId"]
        )
        wrong = next((o for o in all_instances if not o.get("receptacleObjectIds")), None)
        if wrong is None and len(all_instances) > 1:
            wrong = next(
                (o for o in all_instances if not any("Pot" in rid for rid in (o.get("receptacleObjectIds") or []))),
                all_instances[0]
            )
        obj = wrong if wrong is not None else all_instances[0]
        print(f"[AMBIGUOUS_PLAN] Toggling wrong burner: {obj['objectId']} instead of the one holding the pot")
    else:
        found_obj = False
        for obj_unity_name, v in taskUtil.unity_name_map.items():
            if v == obj_type:
                obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["name"] == obj_unity_name)
                found_obj = True
                break
        if not found_obj:
            obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
    obj_id = obj['objectId']

    # if navigation is required
    if not obj['visible'] and obj['objectType'] not in taskUtil.objs_w_unk_loc:
        navigate_to_obj(taskUtil, obj['objectType'], obj_id=obj['objectId'], replan=replan)
    else:
        # look at object
        robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
        look_at(taskUtil, target_pos=obj['position'], robot_pos=robot_pos, replan=replan)

    # retrieve the stove knob corresponding to the chosen stove burner
    if "StoveBurner" in obj_type:
        for o in taskUtil.controller.last_event.metadata["objects"]:
            if 'StoveKnob' in o['objectType'] and o['controlledObjects'] is not None \
                    and o['controlledObjects'][0] == obj_id:
                obj_id = o['objectId']

    execute_action = True
    if obj_type == 'Television':
        remote_control_obj = [obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == 'RemoteControl']
        if len(remote_control_obj) > 0 and not remote_control_obj[0]['isPickedUp']:
            execute_action = False

    if execute_action:
        e = taskUtil.controller.step(
            action="ToggleObjectOn",
            objectId=obj_id,
            forceAction=False
        )
        error = did_action_fail(e)
        if error is not None:
            return error

        # print("ToggleObjectOn: ", e)
    task_utils.save_data(taskUtil, e, replan=replan)
    taskUtil.interact_actions[taskUtil.counter] = "Toggle on " + obj_type_in_sim.lower()
    taskUtil.controller.step(action="Done")
    # add sound to dict if action success
    if execute_action and e.metadata["lastActionSuccess"] and ("Toggle on " + obj_type.split('-')[0]) in SOUND_PATH:
        taskUtil.sounds[taskUtil.counter-1] = SOUND_PATH["Toggle on " + obj_type.split('-')[0]]
    time.sleep(0.5)

    # todo potential error source
    # Post-processing for cleaning and filling up with water (need to do this as thor put_in primitive does not put the object directly below the faucet)
    faucet_objs = [o for o in taskUtil.controller.last_event.metadata["objects"] if o["objectType"] == "Faucet"]
    src_obj = next(o for o in taskUtil.controller.last_event.metadata["objects"] if o["objectId"] == obj['objectId'])
    if src_obj['isToggled'] and src_obj["objectType"]=="Faucet":
        # if single faucet:
        if len(faucet_objs) == 1:
            for obj in taskUtil.controller.last_event.metadata["objects"]:
                parentReceptacles = obj['parentReceptacles']
                if parentReceptacles is not None:
                    for parent in parentReceptacles:
                        # change state for object in sink
                        if "Sink" in parent:
                            e = taskUtil.controller.step(
                                action="CleanObject",
                                objectId=obj['objectId'],
                                forceAction=True
                            )
                            #was_action_successful(e)
                            e = taskUtil.controller.step(
                                action="FillObjectWithLiquid",
                                objectId=obj['objectId'],
                                fillLiquid='water',
                                forceAction=True
                            )
                            #was_action_successful(e)
        # if multiple faucets:
        else:
            src_obj_parent_receptacle = [p for p in src_obj['parentReceptacles'] if "SinkBasin" in p]
            for obj in taskUtil.controller.last_event.metadata["objects"]:
                parentReceptacles = obj['parentReceptacles']
                if parentReceptacles is not None:
                    for parent in parentReceptacles:
                        if parent in src_obj_parent_receptacle:
                            e = taskUtil.controller.step(
                                action="CleanObject",
                                objectId=obj['objectId'],
                                forceAction=True
                            )
                            #was_action_successful(e)
                            e = taskUtil.controller.step(
                                action="FillObjectWithLiquid",
                                objectId=obj['objectId'],
                                fillLiquid='water',
                                forceAction=True
                            )
                            #was_action_successful(e)


def toggle_off(taskUtil, obj_type, fail_execution=False, replan=False):
    print(f"[INFO] Execute action: Toggling off", obj_type)
    e = taskUtil.controller.last_event
    obj_type_in_sim = obj_type
    if obj_type in NAME_MAP:
        obj_type_in_sim = NAME_MAP[obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            obj_type = taskUtil.failure_injection_params['wrong_obj_type']

    if fail_execution:
        e = taskUtil.controller.last_event
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Toggle off " + obj_type_in_sim.lower()
        return

    found_obj = False
    for obj_unity_name, v in taskUtil.unity_name_map.items():
        if v == obj_type:
            obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["name"] == obj_unity_name)
            found_obj = True
            break
    if not found_obj:
        obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
    obj_id = obj['objectId']

    # if navigation is required
    if not obj['visible'] and obj['objectType'] not in taskUtil.objs_w_unk_loc:
        navigate_to_obj(taskUtil, obj['objectType'], obj_id=obj['objectId'], replan=replan)
    else:
        # look at object
        robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
        look_at(taskUtil, target_pos=obj['position'], robot_pos=robot_pos, replan=replan)

    # retrieve the stove knob corresponding to the chosen stove burner
    if "StoveBurner" in obj_type:
        for o in taskUtil.controller.last_event.metadata["objects"]:
            if 'StoveKnob' in o['objectType'] and o['controlledObjects'] is not None \
                    and o['controlledObjects'][0] == obj_id:
                obj_id = o['objectId']

    execute_action = True
    # should hold remote control to open TV
    if obj_type == 'Television':
        remote_control_obj = [obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == 'RemoteControl']
        if len(remote_control_obj) > 0 and not remote_control_obj[0]['isPickedUp']:
            execute_action = False

    if execute_action:
        e = taskUtil.controller.step(
            action="ToggleObjectOff",
            objectId=obj_id,
            forceAction=False
        )
        error = did_action_fail(e)
        if error is not None:
            return error
        # print("ToggleObjectOff: ", e)
    task_utils.save_data(taskUtil, e, replan=replan)
    taskUtil.interact_actions[taskUtil.counter] = "Toggle off " + obj_type_in_sim.lower()
    taskUtil.controller.step(action="Done")
    # add sound to dict
    if execute_action and e.metadata["lastActionSuccess"] and ("Toggle off " + obj_type.split('-')[0]) in SOUND_PATH:
        taskUtil.sounds[taskUtil.counter-1] = SOUND_PATH["Toggle off " + obj_type.split('-')[0]]
    time.sleep(0.5)


def open_obj(taskUtil, obj_type, fail_execution=False, replan=False):
    print("[INFO] Execute action: Opening", obj_type)

    ### Mid-layer failure injection - Robot can't interact with another object if it is holding an object ###
    if not is_gripper_empty(taskUtil.controller):
        short_err_msg ="Gripper should be empty to interact with another object"
        print('[ERROR] Action failed: ', short_err_msg)
        return short_err_msg


    src_obj_type_in_sim = obj_type
    if obj_type in NAME_MAP:
        obj_type_in_sim = NAME_MAP[obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            obj_type = taskUtil.failure_injection_params['wrong_obj_type']

    if fail_execution:
        e = taskUtil.controller.last_event
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Open " + obj_type_in_sim.lower()
        return

    found_obj = False
    for obj_unity_name, v in taskUtil.unity_name_map.items():
        if v == obj_type:
            obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["name"] == obj_unity_name)
            found_obj = True
            break
    if not found_obj:
        obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
    obj_id = obj['objectId']

    # if navigation is required
    if not obj['visible'] and obj['objectType'] not in taskUtil.objs_w_unk_loc:
        navigate_to_obj(taskUtil, obj['objectType'], obj_id=obj['objectId'], replan=replan)
    else:
        # look at object
        robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
        look_at(taskUtil, target_pos=obj['position'], robot_pos=robot_pos, replan=replan)

    # Arm mode: move back FIRST to clear counter clipping, then retract arm,
    # then open so the swinging door does not hit the shoulder.
    if _arm_mode():
        _pre = taskUtil.controller.last_event.metadata["agent"]["position"]
        print(f"[ARM-OPEN] pos before MoveBack: x={_pre['x']:.3f} y={_pre['y']:.3f} z={_pre['z']:.3f}")

        # Step 1: back away first — arm may be clipping counter geometry at fridge proximity.
        # Retraction will fail while clipping; creating space first lets it succeed.
        for _i in range(4):
            _mb = taskUtil.controller.step(action="MoveBack", moveMagnitude=0.25)
            _p = _mb.metadata["agent"]["position"]
            print(f"[ARM-OPEN] MoveBack #{_i+1} ok={_mb.metadata['lastActionSuccess']} x={_p['x']:.3f} z={_p['z']:.3f}")

        # Step 2: pull arm inward so base can rise without clipping
        _e_pull = taskUtil.controller.step(
            action="MoveArm",
            position={"x": 0, "y": 0, "z": 0},
            coordinateSpace="armBase",
            speed=1,
            returnToStart=False,
        )
        print(f"[ARM-OPEN] MoveArm pull-in ok={_e_pull.metadata['lastActionSuccess']}")

        # Step 3: raise shoulder base
        _e_base = taskUtil.controller.step(action="MoveArmBase", y=0.7, speed=1)
        print(f"[ARM-OPEN] MoveArmBase y=0.7 ok={_e_base.metadata['lastActionSuccess']}")

        # Step 4: fold arm up in world coords
        _op = taskUtil.controller.last_event.metadata["agent"]["position"]
        _e_arm = taskUtil.controller.step(
            action="MoveArm",
            position={"x": _op["x"], "y": _op["y"] + 0.55, "z": _op["z"]},
            coordinateSpace="world",
            speed=1,
            returnToStart=False,
        )
        print(f"[ARM-OPEN] MoveArm fold-up ok={_e_arm.metadata['lastActionSuccess']}")
        _arm_meta = taskUtil.controller.last_event.metadata.get("arm", {})
        print(f"[ARM-OPEN] arm heldObjects={_arm_meta.get('heldObjects', [])}")

    _pre_open = taskUtil.controller.last_event.metadata["agent"]["position"]
    print(f"[ARM-OPEN] pos before OpenObject: x={_pre_open['x']:.3f} z={_pre_open['z']:.3f}")
    e = taskUtil.controller.step(
        action="OpenObject",
        objectId=obj_id,
        forceAction=False
    )
    print(f"[ARM-OPEN] OpenObject ok={e.metadata['lastActionSuccess']} err={e.metadata.get('errorMessage','')[:80]}")
    error = did_action_fail(e)
    if error is not None:
        # Fallback: force-open covers shoulder collision, visibility failures, and proximity
        # failures that arise when the robot is already adjacent (e.g. Bug A path from pick_up).
        # Applies to both normal iTHOR and ManipulaTHOR arm mode.
        print(f"[ARM-OPEN] ForceOpen (err={str(error)[:60]})")
        e = taskUtil.controller.step(action="OpenObject", objectId=obj_id, forceAction=True)
        print(f"[ARM-OPEN] ForceOpen ok={e.metadata['lastActionSuccess']} err={e.metadata.get('errorMessage','')[:80]}")
        error = did_action_fail(e)
    if error is not None:
        return error
    # print("Open object: ", e)

    task_utils.save_data(taskUtil, e, replan=replan)
    taskUtil.interact_actions[taskUtil.counter] = "Open " + src_obj_type_in_sim.lower()
    taskUtil.controller.step(action="Done")
    # if e.metadata["lastActionSuccess"] and ("Open " + obj_type.split('-')[0]) in SOUND_PATH:
    #     taskUtil.sounds[taskUtil.counter-1] = SOUND_PATH["Open " + obj_type.split('-')[0]]
    time.sleep(0.5)


def close_obj(taskUtil, obj_type, fail_execution=False, replan=False):
    print("[INFO] Execute action: Closing", obj_type)
    obj_type_in_english = obj_type
    if obj_type in NAME_MAP:
        obj_type_in_english = NAME_MAP[obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            obj_type = taskUtil.failure_injection_params['wrong_obj_type']

    if fail_execution:
        e = taskUtil.controller.last_event
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Close " + obj_type_in_english.lower()
        return

    found_obj = False
    for obj_unity_name, v in taskUtil.unity_name_map.items():
        if v == obj_type:
            obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["name"] == obj_unity_name)
            found_obj = True
            break
    if not found_obj:
        obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
    obj_id = obj['objectId']

    # if navigation is required
    if not obj['visible'] and obj['objectType'] not in taskUtil.objs_w_unk_loc:
        navigate_to_obj(taskUtil, obj['objectType'], obj_id=obj['objectId'], replan=replan)
    else:
        # look at object
        robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
        look_at(taskUtil, target_pos=obj['position'], robot_pos=robot_pos, replan=replan)

    # Arm mode: retract arm and back away before closing to avoid shoulder collision
    if _arm_mode():
        _pre_c = taskUtil.controller.last_event.metadata["agent"]["position"]
        print(f"[ARM-CLOSE] pos before retract: x={_pre_c['x']:.3f} z={_pre_c['z']:.3f}")
        # Pull arm inward
        _e_pull = taskUtil.controller.step(action="MoveArm", position={"x": 0, "y": 0, "z": 0}, coordinateSpace="armBase", speed=1, returnToStart=False)
        print(f"[ARM-CLOSE] MoveArm pull-in ok={_e_pull.metadata['lastActionSuccess']}")
        # Raise shoulder
        _e_base = taskUtil.controller.step(action="MoveArmBase", y=0.7, speed=1)
        print(f"[ARM-CLOSE] MoveArmBase y=0.7 ok={_e_base.metadata['lastActionSuccess']}")
        # Back away from door arc
        for _i in range(3):
            _mb = taskUtil.controller.step(action="MoveBack", moveMagnitude=0.25)
            _p = _mb.metadata["agent"]["position"]
            print(f"[ARM-CLOSE] MoveBack #{_i+1} ok={_mb.metadata['lastActionSuccess']} x={_p['x']:.3f} z={_p['z']:.3f}")

    _pre_close = taskUtil.controller.last_event.metadata["agent"]["position"]
    print(f"[ARM-CLOSE] pos before CloseObject: x={_pre_close['x']:.3f} z={_pre_close['z']:.3f}")
    e = taskUtil.controller.step(
        action="CloseObject",
        objectId=obj_id,
        forceAction=False
    )
    print(f"[ARM-CLOSE] CloseObject ok={e.metadata['lastActionSuccess']} err={e.metadata.get('errorMessage','')[:80]}")
    error = did_action_fail(e)
    if error is not None and _arm_mode() and '_col' in str(error):
        print("[ARM-CLOSE] Shoulder collision — forcing door closed")
        e = taskUtil.controller.step(action="CloseObject", objectId=obj_id, forceAction=True)
        print(f"[ARM-CLOSE] ForceClose ok={e.metadata['lastActionSuccess']} err={e.metadata.get('errorMessage','')[:80]}")
        error = did_action_fail(e)
    if error is not None:
        return error
    # print("Close object: ", e)
    task_utils.save_data(taskUtil, e, replan=replan)
    taskUtil.interact_actions[taskUtil.counter] = "Close " + obj_type_in_english.lower()
    taskUtil.controller.step(action="Done")
    # if e.metadata["lastActionSuccess"] and ("Close " + obj_type.split('-')[0]) in SOUND_PATH:
    #     taskUtil.sounds[taskUtil.counter-1] = SOUND_PATH["Close " + obj_type.split('-')[0]]
    time.sleep(0.5)


def slice_obj(taskUtil, obj_type, fail_execution=False, replan=False):
    print("[INFO] Execute action: Slicing", obj_type)
    obj_type_in_sim = obj_type
    if obj_type in NAME_MAP:
        obj_type_in_sim = NAME_MAP[obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            obj_type = taskUtil.failure_injection_params['wrong_obj_type']

    e = taskUtil.controller.last_event
    if fail_execution:
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Slice " + obj_type_in_sim.lower()
        return None

    knife_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == 'Knife')

    obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
    obj_id = obj['objectId']
    obj_pos = obj['position']

    # if navigation is required
    if not obj['visible'] and obj['objectType'] not in taskUtil.objs_w_unk_loc:
        navigate_to_obj(taskUtil, obj['objectType'], replan=replan)

    _arm_held = (taskUtil.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
    _knife_in_arm = any(_h.split("|")[0] == "Knife" for _h in _arm_held)
    if knife_obj['isPickedUp'] or _knife_in_arm:
        robot_pos = taskUtil.controller.last_event.metadata['agent']['position']
        look_at(taskUtil, target_pos=obj_pos, robot_pos=robot_pos, replan=replan)
        obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
        obj_id = obj['objectId']
        e = taskUtil.controller.step(
            action="SliceObject",
            objectId=obj_id,
            forceAction=False
        )
        error = did_action_fail(e)
        if error is not None:
            return error
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Slice " + obj_type_in_sim.lower()
        taskUtil.controller.step(action="Done")
        if e.metadata["lastActionSuccess"] and ("Slice " + obj_type.split('-')[0]) in SOUND_PATH:
            taskUtil.sounds[taskUtil.counter-1] = SOUND_PATH["Slice " + obj_type.split('-')[0]]
            return None
        return None
    else:
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Slice " + obj_type_in_sim.lower()
        return None


# Primitive 10
def crack_obj(taskUtil, obj_type, fail_execution=False, replan=False):
    obj_type_in_sim = obj_type
    if obj_type in NAME_MAP:
        obj_type_in_sim = NAME_MAP[obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            obj_type = taskUtil.failure_injection_params['wrong_obj_type']

    obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
    # skip the action if failure is injected or the object is not picked up by the robot
    if fail_execution or not obj['isPickedUp']:
        e = taskUtil.controller.last_event
        task_utils.save_data(taskUtil, e, replan=replan)
        taskUtil.interact_actions[taskUtil.counter] = "Crack " + obj_type_in_sim.lower()
        return

    obj_id = obj['objectId']
    e = taskUtil.controller.step(
        action="BreakObject",
        objectId=obj_id,
        forceAction=False
    )
    error = did_action_fail(e)
    if error is not None:
        return error
    #print("BreakObject: ", e)

    if e.metadata["lastActionSuccess"] and ("Crack " + obj_type.split('-')[0]) in SOUND_PATH:
        taskUtil.sounds[taskUtil.counter] = SOUND_PATH["Crack " + obj_type.split('-')[0]]

    # after cracking, the cracked object is dropped in thor. So, need to pick it up again
    obj_types = sorted([obj["objectType"] for obj in taskUtil.controller.last_event.metadata["objects"]])
    if obj_type in OBJ_SLICED_MAP:
        obj_slice_type = OBJ_SLICED_MAP[obj_type]
        if obj_slice_type in obj_types:
            obj_type = obj_slice_type
    obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
    obj_id = obj['objectId']
    e = taskUtil.controller.step(
            action="PickupObject",
            objectId=obj_id,
            forceAction=True,
            manualInteract=False
        )
    error = did_action_fail(e)
    if error is not None:
        return error
    #print("PickUpObject (cracked): ", e)
    task_utils.save_data(taskUtil, e, replan=replan)
    taskUtil.interact_actions[taskUtil.counter] = "Crack " + obj_type_in_sim.lower()
    taskUtil.controller.step(action="Done")
    time.sleep(0.5)


def pour(taskUtil, src_obj_type, target_obj_type, fail_execution=False, replan=False):
    print(f"[INFO] Execute action: Pouring liquid from {src_obj_type} to {target_obj_type}")
    liquid_type = None
    src_obj_type_in_sim = src_obj_type
    if src_obj_type in NAME_MAP:
        src_obj_type_in_sim = NAME_MAP[src_obj_type]
    target_obj_type_in_sim = target_obj_type
    if target_obj_type in NAME_MAP:
        target_obj_type_in_sim = NAME_MAP[target_obj_type]

    if taskUtil.chosen_failure == "wrong_perception":
        if src_obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            src_obj_type = taskUtil.failure_injection_params['wrong_obj_type']
        elif target_obj_type == taskUtil.failure_injection_params['correct_obj_type']:
            target_obj_type = taskUtil.failure_injection_params['wrong_obj_type']
    try:
        target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == target_obj_type)
    except StopIteration as e:
        print('[ERROR] Target object not found:',target_obj_type)
        return

    target_obj_id = target_obj['objectId']
    try:
        src_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == src_obj_type)
    except StopIteration as e:
        print('[ERROR] Source object not found:',src_obj_type)
        return
    src_obj_id = src_obj['objectId']

    # if navigation is required
    if not target_obj['visible'] and target_obj['objectType'] not in taskUtil.objs_w_unk_loc:
        navigate_to_obj(taskUtil, target_obj['objectType'], replan=replan)

    # if obj_in_hand is True and obj_in_hand has liquid
    obj_in_hand = None
    for obj in taskUtil.controller.last_event.metadata['objects']:
        if obj['isPickedUp'] == True:
            obj_in_hand = obj
            break

    if obj_in_hand is not None and obj_in_hand["isFilledWithLiquid"] and src_obj_id == obj_in_hand['objectId']:
        liquid_type = obj_in_hand['fillLiquid']

        if fail_execution:
            e = taskUtil.controller.last_event
            task_utils.save_data(taskUtil, e, replan=replan)
            # if liquid_type is not None:
            #     taskUtil.interact_actions[taskUtil.counter] = f"Pour {liquid_type.lower()} from " + src_obj_type_in_sim.lower() + " into " + target_obj_type_in_sim.lower()
            # else:
            #     taskUtil.interact_actions[taskUtil.counter] = f"Pour liquid from {src_obj_type_in_sim.lower()} into {target_obj_type_in_sim.lower()}"
            return

        e = taskUtil.controller.step(
            action="EmptyLiquidFromObject",
            objectId=src_obj_id,
            forceAction=False
        )
        error = did_action_fail(e)
        if error is not None:
            return error
        e = taskUtil.controller.step(
            action="FillObjectWithLiquid",
            objectId=target_obj_id,
            fillLiquid=liquid_type.lower(),
            forceAction=False
        )
        if target_obj['canFillWithLiquid']:
            # Does not make sense to check success for Thor non-fillable objects like Sink
            error = did_action_fail(e)
            if error is not None:
                return error

        # print("FillWithLiquid: ", e)
        task_utils.save_data(taskUtil, e, replan=replan)
        # if liquid_type is not None:
        #     taskUtil.interact_actions[taskUtil.counter] = f"Pour {liquid_type.lower()} from " + src_obj_type_in_sim.lower() + " into " + target_obj_type_in_sim.lower()
        # else:
        #     taskUtil.interact_actions[taskUtil.counter] = f"Pour liquid from {src_obj_type_in_sim.lower()} into {target_obj_type_in_sim.lower()}"
        taskUtil.controller.step(action="Done")

    if liquid_type is not None and e.metadata["lastActionSuccess"] and f"Pour {liquid_type.lower()} into {target_obj_type.split('-')[0]}" in SOUND_PATH:
        taskUtil.sounds[taskUtil.counter-1] = SOUND_PATH[f"Pour {liquid_type.lower()} into {target_obj_type.split('-')[0]}"]
    time.sleep(0.5)


def drop(taskUtil, failure_injection_idx=None):
    obj_in_hand = None
    for obj in taskUtil.controller.last_event.metadata['objects']:
        if obj['isPickedUp'] == True:
            obj_in_hand = obj
            break
    if obj_in_hand is None and _arm_mode():
        arm_held = (taskUtil.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
        _pickupable = {o['objectId']: o for o in taskUtil.controller.last_event.metadata["objects"]
                       if o.get('pickupable', False)}
        for oid in arm_held:
            if oid in _pickupable:
                obj_in_hand = _pickupable[oid]
                break
    if obj_in_hand is not None:
        if _arm_mode():
            e = taskUtil.controller.step(action="ReleaseObject")
        else:
            e = taskUtil.controller.step(
                action="DropHandObject",
                forceAction=True
            )
        error = did_action_fail(e)
        if error is not None:
            return error
        if e.metadata["lastActionSuccess"] and ("Drop " + obj_in_hand['objectType'].split('-')[0]) in SOUND_PATH:
            taskUtil.sounds[taskUtil.counter] = SOUND_PATH["Drop " + obj_in_hand['objectType'].split('-')[0]]
        # print("DropHandObject: ", e)
        obj_id = obj_in_hand['objectId']
        if (BREAK_ON_DROP and obj_in_hand['breakable'] == True) or obj_in_hand['objectType'] in BREAK_ON_DROP_OBJECTS:
            e = taskUtil.controller.step(
                action="BreakObject",
                objectId=obj_id,
                forceAction=True # need this flag because the object is not in the hand
            )
            error = did_action_fail(e)
            if error is not None:
                return error
        elif obj_in_hand['isFilledWithLiquid']:
            # if the non-brekable object is a container and filled with liquid, empty it
            e = taskUtil.controller.step(
                action="EmptyLiquidFromObject",
                objectId=obj_id,
                forceAction=True
            )
            error = did_action_fail(e)
            if error is not None:
                return error
        taskUtil.gt_failure['gt_failure_reason'] = "Dropped " + obj_in_hand['objectType']
        taskUtil.gt_failure['gt_failure_step'] = taskUtil.counter+1
        taskUtil.objs_w_unk_loc.append(obj_in_hand['objectType'])
        #taskUtil.failures_already_injected.append([taskUtil.chosen_failure, failure_injection_idx])
        taskUtil.failure_added = True
        return None
    return None


def dirty_obj(taskUtil, obj_type):
    src_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
    e = taskUtil.controller.step(
        action="DirtyObject",
        objectId=src_obj["objectId"],
        forceAction=True
    )
    error = did_action_fail(e)
    if error is not None:
        return error
    #print("DirtyObject: ", e)
    taskUtil.controller.step(action="Done")


def place_between(taskUtil, obj_type, type1, type2):
    """Place obj_type at the midpoint between type1 and type2."""
    objs_meta = taskUtil.controller.last_event.metadata["objects"]
    obj = next((o for o in objs_meta if o["objectType"] == obj_type), None)
    o1 = next((o for o in objs_meta if o["objectType"] == type1), None)
    o2 = next((o for o in objs_meta if o["objectType"] == type2), None)
    if obj is None or o1 is None or o2 is None:
        return f"Object not found among: {obj_type}, {type1}, {type2}"
    mid_x = (o1["position"]["x"] + o2["position"]["x"]) / 2
    mid_z = (o1["position"]["z"] + o2["position"]["z"]) / 2
    mid_y = max(o1["position"]["y"], o2["position"]["y"]) + 0.12
    e = taskUtil.controller.step(
        action="PlaceObjectAtPoint",
        objectId=obj["objectId"],
        position={"x": mid_x, "y": mid_y, "z": mid_z},
    )
    if not e.metadata["lastActionSuccess"]:
        return f"Could not place {obj_type} between {type1} and {type2}"
    taskUtil.controller.step(action="Done")


def init_obj_on(taskUtil, obj_type, receptacle_type, near_type=None):
    """Teleport obj_type onto the surface of receptacle_type. Used as a preaction
    to place objects that start in undesired locations (e.g. Plate inside Cabinet).
    near_type: if given, pick the receptacle candidate closest to that object type."""
    objs_meta = taskUtil.controller.last_event.metadata["objects"]
    obj = next((o for o in objs_meta if o["objectType"] == obj_type), None)
    candidates = [o for o in objs_meta if o["objectType"] == receptacle_type]
    if near_type is not None:
        near_obj = next((o for o in objs_meta if o["objectType"] == near_type), None)
        if near_obj is not None:
            np = near_obj["position"]
            candidates.sort(key=lambda c: (c["position"]["x"] - np["x"]) ** 2
                                          + (c["position"]["z"] - np["z"]) ** 2)
    if obj is None or not candidates:
        return f"Object {obj_type} or receptacle {receptacle_type} not found in scene"
    # Use PlaceObjectAtPoint instead of SetObjectPoses: the latter permanently reduces
    # metadata["objects"] in AI2-THOR 5.0.0 with no way to restore it without a scene reset.
    # Try each candidate receptacle in order until placement succeeds.
    for receptacle in candidates:
        top_y = (
            receptacle["position"]["y"]
            + receptacle["axisAlignedBoundingBox"]["size"]["y"] / 2
            + 0.05
        )
        target_pos = {"x": receptacle["position"]["x"], "y": top_y, "z": receptacle["position"]["z"]}
        e = taskUtil.controller.step(
            action="PlaceObjectAtPoint",
            objectId=obj["objectId"],
            position=target_pos,
        )
        if e.metadata["lastActionSuccess"]:
            break
    else:
        return f"Could not place {obj_type} on any {receptacle_type}: all candidates blocked"
    taskUtil.controller.step(action="Done")


def fill_obj(taskUtil, obj_type, liquid_type):
    obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == obj_type)
    e = taskUtil.controller.step(
        action="FillObjectWithLiquid",
        objectId=obj['objectId'],
        fillLiquid=liquid_type,
        forceAction=True
    )
    error = did_action_fail(e)
    if error is not None:
        return error
    #print("FillWithLiquid: ", e)
    taskUtil.controller.step(action="Done")

def tilt_camera(task, final_tilt):
    if final_tilt > 0:
        e = task.controller.step(
            action="LookDown",
            degrees=final_tilt
        )
    elif final_tilt < 0:
        e = task.controller.step(
            action="LookUp",
            degrees=-final_tilt
        )
    # print("Tilt camera: ", e)

def look_at(task, robot_pos=None, target_pos=None, replan=False, center_to_camera_disp=0.6, rep=0):
    robot_y = robot_pos['y'] + center_to_camera_disp
    yaw = np.arctan2(target_pos['x'] - robot_pos['x'], target_pos['z'] - robot_pos['z'])
    yaw = math.degrees(yaw)

    tilt = -np.arctan2(target_pos['y'] - robot_y,
                       np.sqrt((target_pos['z'] - robot_pos['z']) ** 2 + (target_pos['x'] - robot_pos['x']) ** 2))
    tilt = np.round(math.degrees(tilt), 1)
    org_tilt = task.controller.last_event.metadata['agent']['cameraHorizon']
    final_tilt = tilt - org_tilt
    if tilt > 60:
        final_tilt = 60
    if tilt < -30:
        final_tilt = -30
    final_tilt = np.round(final_tilt, 1)

    e = task.controller.step(action="Teleport", **robot_pos, rotation=dict(x=0, y=yaw, z=0), forceAction=True)
    #save_data(task, e, replan=replan)
    task.controller.step(action="Done")
    # print("tilt degree: ", final_tilt)
    if final_tilt > 0:
        e = task.controller.step(
            action="LookDown",
            degrees=final_tilt
        )
    elif final_tilt < 0:
        e = task.controller.step(
            action="LookUp",
            degrees=-final_tilt
        )
    #save_data(task, e, replan=replan)
    # todo Look at action will be changed so no error handling for now


def place_obj(taskUtil, failure_injection_params):
    if taskUtil.chosen_failure == "occupied_put":
        src_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == failure_injection_params['src_obj_type'])
        target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == failure_injection_params['target_obj_type'])
        e = taskUtil.controller.step(
            action="PickupObject",
            objectId=src_obj['objectId'],
            forceAction=True,
            manualInteract=False
        )
        taskUtil.controller.step(action='Done')
        if failure_injection_params['target_obj_type'] == 'Microwave':
            taskUtil.controller.step(
                action="OpenObject",
                objectId=target_obj['objectId'],
                forceAction=True
            )
            e = taskUtil.controller.step(
                action="PutObject",
                objectId=target_obj['objectId'],
                forceAction=True
            )
            taskUtil.controller.step(
                action="CloseObject",
                objectId=target_obj['objectId'],
                forceAction=True
            )
            taskUtil.controller.step(action='Done')
            return None
        else:
            e = taskUtil.controller.step(
                action="PutObject",
                objectId=target_obj['objectId'],
                forceAction=True
            )
            return None
    elif taskUtil.chosen_failure == "occupied":
        target_obj_type = failure_injection_params['target_obj_type']
        if "-" in target_obj_type and target_obj_type.split("-")[0] in ['StoveBurner', 'CounterTop']:
            for key, val in taskUtil.unity_name_map.items():
                if val == target_obj_type:
                    target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["name"] == key)
                    break
        else:
            target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == failure_injection_params['target_obj_type'])

        objectPoses = []
        place_location = target_obj['position'].copy()
        objs = taskUtil.controller.last_event.metadata["objects"]
        for obj in objs:
            obj_name = obj['name']
            obj_type = obj['objectType']
            pos = obj['position']
            rot = obj['rotation']
            if not obj['pickupable'] and not obj['moveable']:
                continue
            if obj_type == failure_injection_params['src_obj_type']:
                pos = place_location
                pos['x'] += failure_injection_params['disp_x']
                pos['z'] += failure_injection_params['disp_z']
                pos['y'] += failure_injection_params['disp_y']
            # print("object name: ", obj_name)
            temp_dict = {'objectName': obj_name, 'position': pos, 'rotation': rot}
            objectPoses.append(temp_dict)

        e = taskUtil.controller.step(
            action='SetObjectPoses',
            objectPoses=objectPoses,
            placeStationary=True
        )
        print("SetObjectPoses: ", e)
        taskUtil.controller.step(action='Done')
        return None
    else:
        target_obj = next(obj for obj in taskUtil.controller.last_event.metadata["objects"] if obj["objectType"] == failure_injection_params['target_obj_type'])
        place_location = target_obj['position'].copy()
        objs = taskUtil.controller.last_event.metadata["objects"]
        objectPoses = []
        for obj in objs:
            obj_name = obj['name']
            obj_type = obj['objectType']
            pos = obj['position']
            rot = obj['rotation']
            if not obj['pickupable'] and not obj['moveable']:
                continue
            if obj_type == failure_injection_params['src_obj_type']:
                pos = place_location
                pos['x'] += failure_injection_params['disp_x']
                pos['z'] += failure_injection_params['disp_z']
                pos['y'] += failure_injection_params['disp_y']
            # print("object name: ", obj_name)
            temp_dict = {'objectName': obj_name, 'position': pos, 'rotation': rot}
            objectPoses.append(temp_dict)
        e = taskUtil.controller.step(
            action='SetObjectPoses',
            objectPoses=objectPoses,
            placeStationary = False
        )
        error = did_action_fail(e)
        if error is not None:
            return error
        taskUtil.controller.step(action='Done')
        print("SetObjectPoses: ", e)
        return None


def place_obj_in_small_receptacle(task, place_location, replan=False):
    print("[INFO] Running primitive to place object in small receptacle")
    robot_pos = task.controller.last_event.metadata['agent']['position']
    tilt = task.controller.last_event.metadata['agent']['cameraHorizon']
    dist = np.sqrt((robot_pos['x'] - place_location['x']) ** 2 + (robot_pos['z'] - place_location['z']) ** 2)

    tilt = np.round(tilt, 1)
    dist = np.round(dist, 1) - 0.4
    #print("tilt, dist: ", tilt, dist)
    # Look straight (tilt = 0)
    if tilt > 0:
        e = task.controller.step(
            action="LookUp",
            degrees=tilt
        )
    else:
        e = task.controller.step(
            action="LookDown",
            degrees=tilt
        )
    #print("Look: ", e)
    task.controller.step(action="Done")

    # Move object over receptacle
    e = task.controller.step(
        action="MoveHeldObjectAhead",
        moveMagnitude=dist,
        forceVisible=False
    )
    error = did_action_fail(e)
    if error is not None:
        return error
    task.controller.step(action='Done')
    #print("move object: ", e)

    # Drop object
    e = task.controller.step(
        action="DropHandObject",
        forceAction=False
    )
    error = did_action_fail(e)
    if error is not None:
        return error
    task.controller.step(action='Done')
    #print("drop object: ", e)

    # Look at the receptacle again
    if tilt > 0:
        e = task.controller.step(
            action="LookDown",
            degrees=tilt
        )
    else:
        e = task.controller.step(
            action="LookUp",
            degrees=tilt
        )
    #print("Look: ", e)
    task_utils.save_data(task, e, replan=replan)
    task.controller.step(action="Done")
    time.sleep(0.5)
    return None


# helper function to place an object on a large receptacle such as a countertop
def place_obj_on_large_receptacle(task, src_obj, target_obj_type, thresh=0.8, target_obj_id=None, replan=False):
    print("[INFO] Running primitive to place object on large receptacle")
    if target_obj_id is None:
        print("target object id is not specified.")
    else:
        print("target object id:", target_obj_id)
    target_obj_type_in_sim = target_obj_type
    if target_obj_type in NAME_MAP:
        target_obj_type_in_sim = NAME_MAP[target_obj_type]
    src_obj_type, src_obj_id = src_obj['objectType'], src_obj['objectId']
    src_obj_type_in_sim = src_obj_type
    if src_obj_type in NAME_MAP:
        src_obj_type_in_sim = NAME_MAP[src_obj_type]

    if task.chosen_failure == "wrong_perception":
        if src_obj_type == task.failure_injection_params['correct_obj_type']:
            src_obj_type = task.failure_injection_params['wrong_obj_type']
        elif target_obj_type == task.failure_injection_params['correct_obj_type']:
            target_obj_type = task.failure_injection_params['wrong_obj_type']

    target_objs = []
    if target_obj_id is None:
        if "-" not in target_obj_type:
            robot_pos = task.controller.last_event.metadata['agent']['position']
            for obj in task.controller.last_event.metadata["objects"]:
                if obj["objectType"] == target_obj_type:
                    temp_obj_pos = obj['position']
                    dist = np.sqrt((robot_pos['x'] - temp_obj_pos['x']) ** 2 + (robot_pos['z'] - temp_obj_pos['z']) ** 2)
                    tup = (dist, obj)
                    target_objs.append(tup)
            target_objs = sorted(target_objs, key=lambda d: d[0])
        else:
            for obj_unity_name, v in task.unity_name_map.items():
                if v == target_obj_type:
                    target_obj = next(obj for obj in task.controller.last_event.metadata["objects"] if obj["name"] == obj_unity_name)
                    target_objs.append((0, target_obj))
    else: # target_obj_id is specified
        target_obj = next(obj for obj in task.controller.last_event.metadata["objects"] if obj["objectId"] == target_obj_id)
        target_objs.append((0, target_obj))

    # check if target object is in view
    found_obj = False
    for dist, target_obj in target_objs:
        target_obj_id = target_obj['objectId']
        e = task.controller.step(
            action="GetSpawnCoordinatesAboveReceptacle",
            objectId=target_obj_id,
            anywhere=False
        )
        #print("spawnPoints: ", e)
        if e.metadata['lastActionSuccess'] and len(e.metadata['actionReturn']) > 0:
            found_obj = True
            print("receptacle found in current view")
            break

    # navigate to the closest target object
    if not found_obj:
        for i in range(len(target_objs)):
            _, target_obj = target_objs[i]
            print("[INFO] Navigate to the closest target object:", target_obj['objectId'])
            navigate_to_obj(task, target_obj['objectType'], obj_id=target_obj['objectId'], replan=replan)
            e = task.controller.step(
                action="GetSpawnCoordinatesAboveReceptacle",
                objectId=target_obj['objectId'],
                anywhere=True
            )
            # print("GetSpawnCoordinatesAboveReceptacle: ", e)
            if e.metadata['actionReturn'] is not None:
                break
        target_obj_type_in_sim = NAME_MAP[task.unity_name_map[target_obj['name']]]

    print("chosen counterTop:", target_obj_id)
    task.controller.step(action="Done")
    time.sleep(0.5)
    place_locations = e.metadata['actionReturn']
    # print("total potential place points: ", len(place_locations))

    # find valid locations on the receptacle to put object
    placed = False
    visible = False
    robot_pos = task.controller.last_event.metadata['agent']['position']

    counter = 0
    while (not placed or not visible):
        counter += 1
        #todo potential error source
        # if too many trials, just drop the object
        if counter > 200:
            e = task.controller.step(
                action="DropHandObject",
                forceAction=False
            )
            print("DropHandObject: ", e)
            break
        visible = False
        placed = False

        # TODO comment the code below to enable non-deterministic placement.
        #  PlaceObjectAtPoint teleports object and should not be used
        place_location = np.random.choice(place_locations)
        # place point should be close enough to robot
        dist = np.sqrt((robot_pos['x'] - place_location['x']) ** 2 + (robot_pos['z'] - place_location['z']) ** 2)
        if dist > thresh:
            continue
        e = task.controller.step(
            action="PlaceObjectAtPoint",
            objectId=src_obj_id,
            position=place_location
        )
        error = did_action_fail(e)
        if error is not None:
            return error
        # print("PlaceObjectAtPoint: ", e)
        task.controller.step(action="Done")
        if e.metadata['lastActionSuccess']:
            placed = True
        if src_obj['visible']:
            visible = True
    
    task_utils.save_data(task, e, replan=replan)
    look_at(task, robot_pos, place_location, replan)
    task.interact_actions[task.counter] = "Put " + src_obj_type_in_sim.lower() + " on " + target_obj_type_in_sim.lower()
    return None