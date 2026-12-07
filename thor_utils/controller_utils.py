import os
import time
from datetime import datetime
import numpy as np
from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import pytorch_cos_sim
from LLM_utils.LLMReasoners import FailureRecoveryClassifer
from reflect_utils.action_primitives import *
from reflect_utils.task_utils import TaskUtil, save_data, generate_video
from thor_utils.world_model_utils import get_active_state
from utils.global_constants import visibilityDistance, gridSize, renderDepthImage, renderInstanceSegmentation, width, \
    height, fieldOfView, data_path, all_action_primitives, physical_args


class MetaController:
    """
    Represents a controller for managing and simulating tasks within a scene.

    The MetaController class is designed to interact with ai2thor's Controller with a set of helper functions

    :ivar nl_instruction: The natural language instruction for the current task.
    :type nl_instruction: Optional[str]
    :ivar taskUtil: Utility object for managing task-specific configurations.
    :type taskUtil: Optional[TaskUtil]
    :ivar scene_name: Name of the currently loaded simulation scene.
    :type scene_name: str
    :ivar controller: The AI2-THOR controller configured for the scene and task.
    :type controller: Controller
    :ivar replan_cnt: Counter tracking the number of replanning operations.
    :type replan_cnt: int
    :ivar replan_limit: Maximum limit for replanning attempts.
    :type replan_limit: int
    :ivar device: Computational device used for processing (e.g., "cpu").
    :type device: str
    :ivar translation_lm: Language model for encoding actions and instructions.
    :type translation_lm: SentenceTransformer
    :ivar action_list_embedding: Tensor representation of encoded action primitives.
    :type action_list_embedding: Tensor
    """
    def __init__(self, scene_name, llm_wrapper=None, task_dict=None, headless=False):
        self.nl_instruction = None
        self.taskUtil = None
        self.scene_name = scene_name
        render_gpu = os.environ.get("AI2THOR_RENDER_GPU", "0")
        try:
            render_gpu_idx = int(render_gpu)
        except ValueError:
            render_gpu_idx = 0

        controller_params = {
            "agentMode": "arm" if os.environ.get('ARM_AGENT', '0') == '1' else "default",
            "massThreshold": None,
            "scene": scene_name,
            "visibilityDistance": visibilityDistance,
            "gridSize": gridSize,
            "renderDepthImage": renderDepthImage,
            "renderInstanceSegmentation": renderInstanceSegmentation,
            "width": width,
            "height": height,
            "fieldOfView": fieldOfView,
            # Force Unity rendering to a specific GPU (default: 0) to avoid
            # missing Vulkan mappings on GPUs that are masked via CUDA_VISIBLE_DEVICES.
            "gpu_device": render_gpu_idx
        }
        
        if headless:
            # Use CloudRendering platform for headless compute clusters
            controller_params["platform"] = CloudRendering
            # Set quality to reduce resource usage
            controller_params["quality"] = "Very Low"
        else:
            controller_params["headless"] = False

        # Prefer first visible CUDA device for Unity rendering. Some clusters only expose
        # Vulkan mappings for GPU 0, so retry there if the initially visible GPU is unsupported.
        controller_params["gpu_device"] = 0
        original_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")

        def build_controller(force_cvd: str | None = None):
            prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
            if force_cvd is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = force_cvd
            try:
                return Controller(**controller_params)
            finally:
                if force_cvd is not None:
                    if prev_cvd is None:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd

        try:
            # Always force Unity to see the specified render GPU (default: 0)
            self.controller = build_controller(force_cvd=str(render_gpu_idx))
        except KeyError as e:
            # Fallback to GPU 0 for Vulkan mapping issues (e.g., KeyError: 2)
            fallback_cvd = "0"
            print(f"[MetaController] Failed to init AI2-THOR with CUDA_VISIBLE_DEVICES={original_cvd}: {e}. "
                  f"Retrying with CUDA_VISIBLE_DEVICES={fallback_cvd}.")
            self.controller = build_controller(fallback_cvd)

        self.task_dict = task_dict
        self.replan_cnt = -1
        self.replan_limit = 5
        self.device = "cpu"
        self.translation_lm = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        self.action_list_embedding = self.translation_lm.encode(all_action_primitives
                                                                , batch_size=1,
                                                                convert_to_tensor=True,
                                                                device=self.device)
        self.llm_wrapper = llm_wrapper
        self.recovery_classifier = FailureRecoveryClassifer(llm_wrapper)

        # TODO: change this to a better way of handling ambiguity in object names
        # Essentially, on starting a scene, each object is assigned a unique ID.
        # This can lead to weird world states where spatial relationships are incorrect
        self.controller.step('Done')
        self.obj_type2id = {obj['objectType']: obj['objectId'] for obj in self.controller.last_event.metadata["objects"]}
        self._follow_cam_enabled = True
        self._follow_cam_mode = os.environ.get("FOLLOW_CAM_MODE", "side")
        self._follow_cam_distance = float(os.environ.get("FOLLOW_CAM_DISTANCE", "0.9"))
        self._follow_cam_height = float(os.environ.get("FOLLOW_CAM_HEIGHT", "1.2"))
        self._follow_cam_vertical_angle = float(os.environ.get("FOLLOW_CAM_ANGLE", "12.0"))
        self._latest_frame = None
        self._third_party_camera_id = None
        if self._follow_cam_enabled:
            agent_meta = self.controller.last_event.metadata["agent"]
            cam_pos, cam_rot = self._follow_camera_pose(agent_meta["position"], agent_meta["rotation"])
            event = self.controller.step(
                action="AddThirdPartyCamera",
                position=cam_pos,
                rotation=cam_rot,
                fieldOfView=100,
                skyboxColor="black",
                renderImage=True,
            )
            print(f"[CAMERA] Setup pos={cam_pos} rot={cam_rot}")
            if event.metadata.get("lastActionSuccess", False):
                self._third_party_camera_id = 0
                tp_frames = getattr(event, "third_party_camera_frames", None) or []
                if tp_frames:
                    self._latest_frame = np.array(tp_frames[0])
                    print(f"[CAMERA] Initial frame shape={tp_frames[0].shape}")
                else:
                    print("[CAMERA] AddThirdPartyCamera succeeded but no frames returned")
            else:
                print(f"[CAMERA] AddThirdPartyCamera failed: {event.metadata.get('errorMessage', 'unknown')}")
            self._update_follow_display()

    def _follow_camera_pose(self, agent_pos, agent_rot):
        yaw_rad = np.radians(agent_rot["y"])
        d = self._follow_cam_distance
        h = self._follow_cam_height
        tilt = self._follow_cam_vertical_angle

        if self._follow_cam_mode == "side":
            # Camera 90° to the right of the agent, looking left toward the agent.
            # Shows the arm extending and objects on the counter.
            side_rad = yaw_rad + np.pi / 2
            cam_pos = {
                "x": float(agent_pos["x"] + d * np.sin(side_rad)),
                "y": float(h),
                "z": float(agent_pos["z"] + d * np.cos(side_rad)),
            }
            cam_rot = {
                "x": float(tilt),
                "y": float(agent_rot["y"] - 90),
                "z": 0.0,
            }
        elif self._follow_cam_mode == "front":
            # Camera in front of the agent, looking back at it.
            # Shows what the robot sees + the arm from the front.
            cam_pos = {
                "x": float(agent_pos["x"] + d * np.sin(yaw_rad)),
                "y": float(h),
                "z": float(agent_pos["z"] + d * np.cos(yaw_rad)),
            }
            cam_rot = {
                "x": float(tilt),
                "y": float(agent_rot["y"] + 180),
                "z": 0.0,
            }
        else:
            # "behind" — camera 30° to the agent's left of directly behind.
            # Offset gives a left-shoulder view that shows the arm extending forward.
            # Rotation is computed to always point at the agent (no fixed angle offset).
            # Add offset: going from directly behind toward agent's left means
            # increasing the angle (South → SW → West in clockwise-Y Unity convention).
            offset_rad = yaw_rad + np.pi + np.radians(30)
            cam_pos = {
                "x": float(agent_pos["x"] + d * np.sin(offset_rad)),
                "y": float(h),
                "z": float(agent_pos["z"] + d * np.cos(offset_rad)),
            }
            dx = agent_pos["x"] - cam_pos["x"]
            dz = agent_pos["z"] - cam_pos["z"]
            cam_rot = {
                "x": float(tilt),
                "y": float(np.degrees(np.arctan2(dx, dz))),
                "z": 0.0,
            }
        return cam_pos, cam_rot

    def _update_follow_display(self):
        if not self._follow_cam_enabled or self._third_party_camera_id is None:
            return
        try:
            agent_meta = self.controller.last_event.metadata["agent"]
            cam_pos, cam_rot = self._follow_camera_pose(agent_meta["position"], agent_meta["rotation"])
            event = self.controller.step(
                action="UpdateThirdPartyCamera",
                thirdPartyCameraId=self._third_party_camera_id,
                position=cam_pos,
                rotation=cam_rot,
                renderImage=True,
            )
            if not event.metadata.get("lastActionSuccess", False):
                print(f"[CAMERA] UpdateThirdPartyCamera failed: {event.metadata.get('errorMessage', 'unknown')}")
                return
            tp_frames = getattr(event, "third_party_camera_frames", None) or []
            if tp_frames:
                self._latest_frame = np.array(tp_frames[0])
            else:
                print("[CAMERA] UpdateThirdPartyCamera succeeded but returned no frames")
        except Exception as _cam_exc:
            print(f"[CAMERA] _update_follow_display exception: {_cam_exc}")

    def reset_scene(self,scene_name,task_dict=None):
        """
        Resets the current scene by reinitializing the controller with the same scene name.
        This is useful for starting a new task or resetting the environment to its initial state.
        """
        self.controller.reset(scene=scene_name)
        self.task_dict = task_dict
        self.controller.step('Done')
        self.replan_cnt = -1
        self.replan_limit = 5
        self.obj_type2id = {obj['objectType']: obj['objectId'] for obj in
                            self.controller.last_event.metadata["objects"]}
        self._third_party_camera_id = None
        if getattr(self, "_follow_cam_enabled", False):
            agent_meta = self.controller.last_event.metadata["agent"]
            cam_pos, cam_rot = self._follow_camera_pose(agent_meta["position"], agent_meta["rotation"])
            event = self.controller.step(
                action="AddThirdPartyCamera",
                position=cam_pos,
                rotation=cam_rot,
                fieldOfView=100,
                skyboxColor="black",
                renderImage=True,
            )
            if event.metadata.get("lastActionSuccess", False):
                self._third_party_camera_id = 0
                tp_frames = getattr(event, "third_party_camera_frames", None) or []
                if tp_frames:
                    self._latest_frame = np.array(tp_frames[0])
            self._update_follow_display()

    def do_preactions(self, preactions):
        """
        Executes preactions defined in the task dictionary. Preactions are actions that need to be performed
        before the main task execution, such as rearranging objects or setting up the environment.

        :param task: Dictionary containing task details including preactions.
        """
        # todo refactor to follow the new failure categorization terms
        # Using simpler, unified object re-arrangement API
        for preaction_instr in preactions:
            lis = preaction_instr.split(',')
            lis = [item.strip("() ") for item in lis]
            preaction = lis[0]
            params = lis[1:]
            func = globals()[preaction]
            retval = func(self.taskUtil, *params)
            print('Setup Action: ', preaction, 'Outcome: ', retval)
            if retval is not None:
                exit()

    def set_up_failure_scenario(self, task):
        # Support both 'nl-instruction' and 'name' keys for compatibility
        nl_instruction = task.get('nl-instruction') or task.get('name')
        if not nl_instruction:
            raise ValueError("Task must have 'nl-instruction' or 'name' key")
        self.nl_instruction = nl_instruction

        # Get failure configuration
        chosen_failure = task.get('failure_type') or task.get('chosen_failure')
        failure_injection_params = task.get('failure_injection_params')
        failure_injection = task.get('failure_injection', False)

        reachable_positions = self.controller.step(action="GetReachablePositions").metadata["actionReturn"]
        folder_name = '_'.join(nl_instruction.lower().split() + [self.scene_name])
        run_output_dir = os.environ.get('RUN_OUTPUT_DIR')
        self.taskUtil = TaskUtil(folder_name=folder_name,
                                 controller=self.controller,
                                 reachable_positions=reachable_positions,
                                 failure_injection=task['failure_injection'] if 'failure_injection' in task else False,
                                 index=0,
                                 repo_path=data_path,
                                 chosen_failure=chosen_failure,
                                 failure_injection_params=failure_injection_params,
                                 run_output_dir=run_output_dir)
        shared_llm = getattr(self, "shared_llm_wrapper", None) or self.llm_wrapper
        self.taskUtil.shared_llm_wrapper = shared_llm
        self.taskUtil.nl_instruction = nl_instruction
        self.taskUtil._display_updater = self._update_follow_display
        self.taskUtil.gt_failure = {
            'gt_failure_reason': task.get('gt_failure_reason', ''),
            'gt_failure_step': task.get('gt_failure_step', '')
        }
        if self.taskUtil.chosen_failure in ['blocking', 'occupied', 'occupied_put'] \
                and task.get('failure_injection_params'):
            place_obj(self.taskUtil, task['failure_injection_params'])

        if "preactions" in task:
            self.do_preactions(task['preactions'])

    def default_scenario(self, nl_instruction: str) -> bool | None:

        """
        Sets up a default simulator state based on the given natural language (NL) instruction. Checks
        if the simulation data for the given task already exists in the specified folder. If the
        data exists, it provides options to overwrite or rename.

        :param nl_instruction: This will be used to generate a unique folder name.
        :return: A boolean indicating the success of the operation.
        """
        self.nl_instruction = nl_instruction
        print('\n\nRestoring simulator state ...')
        folder_name = '_'.join(nl_instruction.lower().split()+[self.scene_name])
        print(folder_name)
        if os.path.exists(f"{data_path}/{folder_name}") and nl_instruction!='test':
            # Non-interactive / batch-safe behavior: if HEADLESS_BATCH is set, auto-append timestamp suffix
            if os.environ.get('HEADLESS_BATCH'):
                import time
                suffix = time.strftime('%Y%m%d_%H%M%S')
                folder_name = '_'.join(nl_instruction.lower().split())+f'_{suffix}'
                print(f"[BATCH] Existing data detected. Auto-renaming to {folder_name} (no prompt).")
            else:
                try:
                    text=input("Data already generated for this task. Overwrite? [Y/N] or Rename with suffix \n").strip()
                except EOFError:
                    # Fallback in case stdin not available
                    text=''
                if text in ['n','N']:
                    return True
                elif text in ['y','Y']:
                    pass
                elif text:
                    folder_name = '_'.join(nl_instruction.lower().split())+'_'+text
                else:
                    # Default rename with timestamp when empty response
                    import time
                    folder_name = '_'.join(nl_instruction.lower().split())+'_'+time.strftime('%H%M%S')
                    print(f"[INFO] Auto-renamed folder to {folder_name} due to empty response.")
        reachable_positions = self.controller.step(action="GetReachablePositions").metadata["actionReturn"]
        run_output_dir = os.environ.get('RUN_OUTPUT_DIR')
        self.taskUtil = TaskUtil(folder_name=folder_name, controller=self.controller,
                                 reachable_positions=reachable_positions, failure_injection=False,
                                 index=0, repo_path=data_path, chosen_failure=None,
                                 failure_injection_params=None,
                                 run_output_dir=run_output_dir)
        shared_llm = getattr(self, "shared_llm_wrapper", None) or self.llm_wrapper
        self.taskUtil.shared_llm_wrapper = shared_llm  # for passing the llm_wrapper to the taskUtil
        self.taskUtil.nl_instruction = nl_instruction  # Store the goal in TaskUtil

        return True

    def execute_plan(self, plan, planner, replan_on_exec_error=True, use_gt_explanation=False):
        """

        :param plan:
        :param planner:
        :param replan_on_exec_error:
        :return:
        """
        if not hasattr(self.taskUtil, 'action_log'):
            self.taskUtil.action_log = []
        if not hasattr(self.taskUtil, 'step_timing_log'):
            self.taskUtil.step_timing_log = []

        last_failed_step = None
        last_failed_cause = None

        while True:
            #Store for execution memory
            self.taskUtil.current_plan = plan
            self.taskUtil.current_plan_step_index = 0  # Track which plan step we're executing

            print('Plan:', plan)
            if self.replan_cnt > self.replan_limit:
                self.taskUtil.plan_dump.write('\nMaximum replanning attempts reached!\n')
                return None
            else:
                self.replan_cnt+=1
            self.taskUtil.plan_dump.write('New plan:' + '\n'.join(plan) + '\n°°°°°°°°°°°°°°°°°°°\n')

            new_plan = None

            ### Main execution loop ###
            for i, plan_step in enumerate(plan):
                self.taskUtil.current_plan_step_index = i  # Update current plan step index for execution memory
                _step_start = time.time()
                # check syntax
                syntax_ok, action_step = self.correct_action_syntax(plan_step)
                if not syntax_ok:
                    # Syntax error: No valid argument for action. Correct plan.
                    print('[ERROR] ', action_step)
                    self.taskUtil.action_log.append({
                        'step': i + 1, 'action': action_step.get('failed-action', str(plan_step)),
                        'status': 'failed', 'reason': action_step.get('failure-cause', 'syntax error')
                    })
                    _step_end = time.time()
                    self.taskUtil.step_timing_log.append({
                        'step': i + 1,
                        'action': action_step.get('failed-action', str(plan_step)),
                        'status': 'failed_syntax',
                        'started_at': datetime.fromtimestamp(_step_start).isoformat(),
                        'ended_at': datetime.fromtimestamp(_step_end).isoformat(),
                        'duration_seconds': _step_end - _step_start,
                    })
                    # This means an error occurred, need to replan
                    self.taskUtil.plan_dump.write('\n#### Failure action: ' + action_step['failed-action'] + ' ####\n' +
                                                  action_step['failure-cause'] + '\n\n')
                    try:
                        new_plan = planner.replan(nl_instruction=self.nl_instruction,
                                                  old_plan='\n'.join(plan),
                                                  world_model=self.get_objects_with_location_state(),
                                                  robot_state=self.get_robot_state(),
                                                  failed_step=action_step['failed-action'],
                                                  failure_cause=action_step['failure-cause']
                                                  )
                    except ValueError:
                        self.taskUtil.plan_dump.write('\nMaximum replanning attempts reached!\n')
                        return None
                    break

                lis = action_step.split(',')
                lis = [item.strip("() ") for item in lis]
                action = lis[0]
                params = lis[1:]
                print(f"[STEP] {i+1}/{len(plan)} -> {action_step}")
                # this calls the action primitive function

                func = globals()[action]

                _action_start = time.time()
                failed_cause = func(self.taskUtil, *params)
                _action_dur = time.time() - _action_start
                self._update_follow_display()
                print(f"[TIMING] Action '{action}' execution: {_action_dur:.2f}s")

                if failed_cause:
                    # This means an error occurred, need to classify the failure
                    print('Attempted Thor action primitive: ', self.controller.last_event.metadata['lastAction'])
                    print('[ERROR] Action failed: ', failed_cause)

                    if use_gt_explanation:
                        gt_failed_step = self.task_dict['failed-action-idx']
                        if plan_step == plan[gt_failed_step]:
                            failed_cause = self.task_dict['gt_failure_reason']
                            print(["[INFO] Using GT failure explanation: ", failed_cause])
                    _step_dur = time.time() - _step_start
                    print(f"[TIMING] Step {i+1}/{len(plan)} action='{action}' action_exec={_action_dur:.2f}s total={_step_dur:.2f}s status=failed")
                    self.taskUtil.action_log.append({
                        'step': i + 1, 'action': action_step,
                        'status': 'failed', 'reason': failed_cause
                    })
                    _step_end = time.time()
                    self.taskUtil.step_timing_log.append({
                        'step': i + 1,
                        'action': action_step,
                        'status': 'failed',
                        'started_at': datetime.fromtimestamp(_step_start).isoformat(),
                        'ended_at': datetime.fromtimestamp(_step_end).isoformat(),
                        'action_exec_seconds': _action_dur,
                        'duration_seconds': _step_end - _step_start,
                        'failure_cause': failed_cause,
                    })
                    self.taskUtil.plan_dump.write(
                        '\n#### Failure action: ' + action_step +
                        ' ####\n' + failed_cause + '\n\n'
                    )
                    world_model = self.get_objects_with_location_state()

                    # If the exact same step fails twice in a row, replanning cannot help.
                    if action_step == last_failed_step and failed_cause == last_failed_cause:
                        print(f"[RECOVERY] Same step failed twice with same cause — not recoverable.")
                        self.taskUtil.plan_dump.write('\nSame failure repeated — stopping replanning.\n')
                        return False

                    last_failed_step = action_step
                    last_failed_cause = failed_cause

                    recovery_type = self.recovery_classifier.classify_failure(
                        nl_instruction=self.nl_instruction,
                        plan='\n'.join(plan),
                        world_model=world_model,
                        robot_state=self.get_robot_state(),
                        failed_step=action_step,
                        failure_cause=failed_cause
                    )

                    if recovery_type.get('classification', 'False')=="True": #Robot recoverable
                        if replan_on_exec_error:
                            try:
                                new_plan = planner.replan(nl_instruction=self.nl_instruction,
                                                          old_plan='\n'.join(plan),
                                                          world_model=world_model,
                                                          robot_state=self.get_robot_state(),
                                                          failed_step=action_step,
                                                          failure_cause=failed_cause
                                                          )
                            except ValueError:
                                self.taskUtil.plan_dump.write('\nMaximum replanning attempts reached!\n')
                                return None
                            print(f"[DEBUG] LLM generated plan: {new_plan}")
                            break
                        else:
                            print("[INFO] Replanning is disabled for testing, simply returning False.")
                            return False
                    else: #Human recoverable
                        reasoning = recovery_type.get('reasoning', 'No reasoning provided')
                        print("[INFO] Human recoverable failure. Recovery reasoning: ", reasoning)
                        return False
                    #ToDO Write a postcondition based verification fn
                else:
                    print("[INFO] Action executed successfully:", action_step)
                    self.taskUtil.action_log.append({
                        'step': i + 1, 'action': action_step, 'status': 'ok'
                    })
                    _save_start = time.time()
                    save_data(self.taskUtil, self.controller.last_event) #otherwise flat summary do not save for other stps
                    _save_dur = time.time() - _save_start
                    _step_end = time.time()
                    _step_dur = _step_end - _step_start
                    self.taskUtil.step_timing_log.append({
                        'step': i + 1,
                        'action': action_step,
                        'status': 'ok',
                        'started_at': datetime.fromtimestamp(_step_start).isoformat(),
                        'ended_at': datetime.fromtimestamp(_step_end).isoformat(),
                        'action_exec_seconds': _action_dur,
                        'save_data_seconds': _save_dur,
                        'duration_seconds': _step_dur,
                    })
                    print(f"[TIMING] Step {i+1}/{len(plan)} action='{action}' action_exec={_action_dur:.2f}s save_data={_save_dur:.2f}s total={_step_dur:.2f}s status=ok")

            if new_plan is None:
                break
            plan = new_plan

        # adding two buffer frames in the end
        for _ in range(2):
            e = self.controller.step(action="Done")
            self._update_follow_display()
            save_data(self.taskUtil, e)
        return True

    def correct_action_syntax(self, action_step):
        """

        :param action_step:
        :return:
        """
        current_objects = self.get_object_list()
        step_s = action_step.split(',')

        # handle predicate first
        action_str = '('
        action_primitive = step_s[0].lstrip('(')
        if action_primitive in all_action_primitives:
            pass #exact match
        else: #find the most similar action
            most_similar_idx, similarity = self.find_most_similar(action_primitive,self.action_list_embedding)

            if similarity>=0.55: # todo set empirically
                action_primitive = all_action_primitives[most_similar_idx]
            else:
                #todo What to do here? Ignore the action or replan?
                return (False,
                        {
                            "failed-action": action_step,
                            "failure-cause": "Invalid action name: " + action_primitive + ", in the step: " + action_step + ". Fix using available actions."
                        }
                        )
        action_str += action_primitive

        # now handle arguments
        for arg in step_s[1:]:
            arg = arg.strip()
            if ')' in arg:
                arg=arg.rstrip(')')
            if arg in current_objects:
                pass # exact argument match
            elif ":" in arg:
                # different handling for physical arguments of low-level actions
                if arg.split(':')[0] in physical_args:
                    arg = arg.split(':')[1]
            else:
                object_corpus_embedding = self.translation_lm.encode(current_objects,device=self.device)
                most_similar_idx, similarity = self.find_most_similar(arg, object_corpus_embedding)
                if similarity >= 0.6:  # todo set empirically
                    arg = current_objects[most_similar_idx]
                else:
                    #No valid named object in the simulator. Need to correct plan syntax.
                    # Todo maybe change this to a separate syntax correcting agent
                    return (False,
                            {
                                "failed-action": action_step,
                                "failure-cause": "Invalid object name: "+arg+", in the step: "+action_step+". Fix using available object names."
                            }
                            )
            action_str += ', '+arg
        action_str+=')'
        print(action_step,'-->',action_str)
        return True, action_str



    def get_object_list(self):
        """

        :return:
        """
        return list(set([obj["objectType"] for obj in self.controller.last_event.metadata["objects"]]))

    def get_robot_state(self):
        robot_state = []
        agent_metadata = self.controller.last_event.metadata["agent"]
        if agent_metadata["isStanding"]:
            robot_state.append("Height: standing")
        else:
            robot_state.append("Height: crouched")
        in_gripper = "empty"
        for obj in self.controller.last_event.metadata["objects"]:
            if obj['isPickedUp']:
                in_gripper = "holding " + obj['objectType']
                break
        if in_gripper == "empty":
            # In arm mode, isPickedUp is not set; check arm metadata instead.
            arm_held = (self.controller.last_event.metadata.get("arm") or {}).get("heldObjects", [])
            if arm_held:
                in_gripper = "holding " + arm_held[0].split("|")[0]
        robot_state.append("Gripper: " + in_gripper)
        print("[INFO] Current robot state:", robot_state)
        return robot_state

    def get_objects_and_locations(self):
        """

        :return:
        """
        # todo object ambiguity is not handled
        objects = []
        for obj in self.controller.last_event.metadata["objects"]:
            object_type = obj['objectType']
            if object_type in OBJECTS:
                if object_type not in objects:
                    receptacles = obj['parentReceptacles']
                    if receptacles:
                        # todo handle multi receptacles
                        # todo infer actual spatial relationships (on/in/under)
                        objects.append(object_type + ' on ' + receptacles[0].split('|')[0])
                    else:
                        objects.append(object_type)
        return objects

    def partially_observable_world_model(self):
        """
        Returns a list of objects with their states and locations in the current world state.
        This function is designed to work with partially observable environments where not all
        object states may be visible or known.

        :param self: The MetaController instance
        :return: List of strings representing objects with their states and locations
        """
        objects = []
        for obj in self.controller.last_event.metadata["objects"]:
            object_type = obj['objectType']
            if object_type in OBJ_PARENTS:  # valid objects - includes sliced object names
                if obj['objectId'] == self.obj_type2id[object_type]:  # deduplicate
                    # todo object ambiguity is not handled, Different Object IDs for the same object type is possible 
                    obj_tokens = [object_type]

                    is_visible = obj['visible']
                   # print(obj['objectId'], 'is visible:', is_visible,obj['visible'])
                    if is_visible:
                        obj_tokens.extend([' (visible)'])

                    # add spatial relations
                    receptacles = obj['parentReceptacles']
                    if receptacles:
                        # todo handle multi receptacles
                        # todo determine spatial relationships (on/in/under)
                        if is_visible:
                            obj_tokens.extend(['. Location: ', receptacles[0].split('|')[0]])
                        else:
                            obj_tokens.extend(['. Location: in ', receptacles[0].split('|')[0]])

                    # add states for visible objects
                    if is_visible:
                        state_tokens = []
                        for key in RELEVANT_STATES:
                            state = get_active_state(key, obj[key])
                            if state:
                                state_tokens.append(state)
                        if state_tokens:
                            obj_tokens.extend(['. State: ', ', '.join(state_tokens)])

                    objects.append(''.join(obj_tokens))
        # add gripper object
        print("[INFO] Current world state:")
        print(objects)
        return objects



    def get_objects_with_location_state(self):
        objects = []
        for obj in self.controller.last_event.metadata["objects"]:
            object_type = obj['objectType']
            if object_type in OBJ_PARENTS: # valid objects - includes sliced object names
                if object_type not in objects:  # deduplicate
                    # todo object ambiguity is not handled, Different Object IDs for the same object type is possible
                    obj_tokens = [object_type]

                    # add spatial relations
                    receptacles = obj['parentReceptacles']
                    if receptacles:
                        # todo handle multi receptacles
                        # todo infer actual spatial relationships (on/in/under)
                        obj_tokens.extend(['. Location: in ', receptacles[0].split('|')[0]])

                    # add states
                    state_tokens = []
                    for key in RELEVANT_STATES:
                        state = get_active_state(key, obj[key])
                        if state:
                            state_tokens.append(state)
                    if state_tokens:
                        obj_tokens.extend(['. State: ', ', '.join(state_tokens)])
                    objects.append(''.join(obj_tokens))
        # add gripper object
        print("[INFO] Current world state:", objects)
        return objects

    def find_most_similar(self,query_str, corpus_embedding):
        """

        :param query_str:
        :param corpus_embedding:
        :return:
        """
        query_embedding = self.translation_lm.encode(query_str, convert_to_tensor=True,device=self.device)
        # calculate cosine similarity against each candidate sentence in the corpus
        cos_scores = pytorch_cos_sim(query_embedding, corpus_embedding)[0].detach().cpu().numpy()
        # retrieve high-ranked index and similarity score
        most_similar_idx, matching_score = np.argmax(cos_scores), np.max(cos_scores)
        return most_similar_idx, matching_score

    def generate_video(self,delete_images=False):
        """

        :param delete_images:
        """
        generate_video(self.taskUtil,recovery_video=False,delete_images=delete_images)
