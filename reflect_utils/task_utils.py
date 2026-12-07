import os
import time
import PIL
import json
import imageio
import matplotlib.pyplot as plt
from typing import Dict, List
from collections import deque
from utils.global_constants import root_dir
from reflect_utils.point_cloud_utils import *
from utils.serialization_utils import json_dump

def extract_real_action_info(taskUtil, step_counter):
    """Extract real action information instead of placeholders"""
    action_info = {'action': 'unknown', 'action_type': 'unknown', 'success': True}
    if hasattr(taskUtil, 'current_plan') and taskUtil.current_plan:
        plan_index = getattr(taskUtil, 'current_plan_step_index', 0)
        if plan_index < len(taskUtil.current_plan):
            plan_step = taskUtil.current_plan[plan_index]
            action_info = _parse_plan_step(plan_step)
    if getattr(taskUtil, 'chosen_failure', None) == 'wrong_perception' and hasattr(taskUtil, 'failure_injection_params'):
        correct = taskUtil.failure_injection_params.get('correct_obj_type', '')
        wrong = taskUtil.failure_injection_params.get('wrong_obj_type', '')
        if correct and wrong:
            action_info['action'] = action_info['action'].replace(correct, wrong)
    return action_info

def _parse_plan_step(plan_step):
    """Parse plan step from format 'pick_up, Cup' or ('pick_up', 'Cup')"""
    action_info = {'action': 'unknown', 'action_type': 'unknown', 'success': True}
    if isinstance(plan_step, str):
        if ',' in plan_step:
            parts = [part.strip() for part in plan_step.split(',')]
            action_type = parts[0]
            if len(parts) > 1:
                objects = parts[1:]
                action_info['action'] = f"{action_type}({', '.join(objects)})"
            else:
                action_info['action'] = action_type
            action_info['action_type'] = action_type
        else:
            action_info['action'] = plan_step.strip()
            action_info['action_type'] = plan_step.strip()
    elif isinstance(plan_step, tuple):
        action_type = plan_step[0]
        if len(plan_step) > 1:
            objects = plan_step[1:]
            action_info['action'] = f"{action_type}({', '.join(map(str, objects))})"
        else:
            action_info['action'] = action_type
        action_info['action_type'] = action_type
    return action_info

def transition_detector(current_metadata, previous_metadata):
    """Detect agent held object state transitions between steps"""
    transitions = []
    if not previous_metadata:
        return transitions
    if isinstance(previous_metadata, list):
        print('[DEBUG] previous_metadata is a list - no agent data available')
        return transitions
    curr_held = []
    if current_metadata:
        curr_held = current_metadata.get('agent', {}).get('heldObjectNames', [])
        if not curr_held:
            curr_held = [oid.split('|')[0] for oid in (current_metadata.get('arm') or {}).get('heldObjects', [])]
    prev_held = []
    if isinstance(previous_metadata, dict):
        if 'flat_summary' in previous_metadata:
            prev_held = previous_metadata['flat_summary']['raw_data'].get('held_objects', [])
        elif 'agent' in previous_metadata:
            prev_held = previous_metadata['agent'].get('heldObjectNames', [])
            if not prev_held:
                prev_held = [oid.split('|')[0] for oid in (previous_metadata.get('arm') or {}).get('heldObjects', [])]
    print(f'[DEBUG] Agent state comparison:')
    print(f'  - Previous held: {prev_held}')
    print(f'  - Current held: {curr_held}')
    for obj in prev_held:
        if obj not in curr_held:
            transitions.append({'object': obj, 'transition_type': 'released_by_robot', 'from_state': 'held_by_robot', 'to_state': 'available'})
            print(f'[DEBUG] Detected release: {obj}')
    for obj in curr_held:
        if obj not in prev_held:
            transitions.append({'object': obj, 'transition_type': 'picked_up_by_robot', 'from_state': 'available', 'to_state': 'held_by_robot'})
            print(f'[DEBUG] Detected pickup: {obj}')
    return transitions

class TaskUtil:

    def __init__(self, folder_name, controller, reachable_positions, failure_injection, index, repo_path, chosen_failure, failure_injection_params, counter=0, replan=False, run_output_dir: str | None=None):
        self.counter = counter
        self.repo_path = repo_path
        self.folder_name = folder_name
        if failure_injection:
            self.specific_folder_name = self.get_folder_name(folder_name, index + 1)
        else:
            self.specific_folder_name = folder_name
        self.run_output_dir = run_output_dir
        if self.run_output_dir:
            self.repo_path = run_output_dir
            self.specific_folder_name = ''
        self.controller = controller
        self.grid = self.createGraph()
        self.interact_actions = {}
        self.nav_actions = {}
        self.reachable_positions = reachable_positions
        self.reachable_points = self.get_2d_reachable_points()
        self.failure_added = False
        self.objs_w_unk_loc = []
        self.failures = ['drop', 'failed_action', 'missing_step']
        self.unity_name_map = self.get_unity_name_map()
        self.sounds = {}
        self.failure_injection_params = failure_injection_params
        if failure_injection and chosen_failure is None:
            i = index % len(self.failures)
            self.chosen_failure = self.failures[i]
            print('[INFO] chosen failure:', self.chosen_failure)
        else:
            self.chosen_failure = chosen_failure
        self.gt_failure = {}
        self.failures_already_injected = []
        base_artifact_dir = f'{self.repo_path}/{self.specific_folder_name}'.rstrip('/')
        if not os.path.exists(base_artifact_dir):
            os.system(f'mkdir -p {base_artifact_dir}')
        self.plan_dump = open(f'{base_artifact_dir}/plans.txt', 'w')

    def get_unity_name_map(self):
        obj_list = ['CounterTop', 'StoveBurner', 'Cabinet', 'Faucet', 'Sink']
        obj_rep_map = {}
        for obj in self.controller.last_event.metadata['objects']:
            if obj['objectType'] in obj_list:
                if obj['objectType'] in obj_rep_map:
                    obj_rep_map[obj['objectType']] += 1
                else:
                    obj_rep_map[obj['objectType']] = 1
        for key in obj_rep_map.keys():
            if obj_rep_map[key] == 1:
                obj_list.remove(key)
        unity_name_map = {}
        for obj_type in obj_list:
            counter = 0
            for obj in self.controller.last_event.metadata['objects']:
                if obj['objectType'] == obj_type:
                    counter += 1
                    unity_name_map[obj['name']] = obj_type + '-' + str(counter)
        return unity_name_map

    def get_folder_name(self, folder_name, folder_idx):
        final_folder_name = folder_name + '-' + str(folder_idx)
        return final_folder_name

    def createGraph(self, gridSize=0.25, min=-5, max=5.1):
        grid = np.mgrid[min:max:gridSize, min:max:gridSize].transpose(1, 2, 0)
        return grid

    def get_2d_reachable_points(self):
        reachable_points = []
        for p in self.reachable_positions:
            reachable_points.append([p['x'], p['z']])
        reachable_points = np.array(reachable_points)
        return reachable_points

    def get_reasoning_json(self):
        with open(f'{root_dir}/state_summary/{self.specific_folder_name}/reasoning.json') as f:
            reasoning_json = json.load(f)
        return reasoning_json

def closest_position(object_position: Dict[str, float], reachable_positions: List[Dict[str, float]]) -> Dict[str, float]:
    out = reachable_positions[0]
    min_distance = float('inf')
    for pos in reachable_positions:
        dist = sum([(pos[key] - object_position[key]) ** 2 for key in ['x', 'z']])
        if dist < min_distance:
            min_distance = dist
            out = pos
    return out

def get_sorted_positions(object_position: Dict[str, float], reachable_positions: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """
    Sorts the reachable positions based on their distance from the object position.
    """
    sorted_positions = sorted(reachable_positions, key=lambda pos: sum([(pos[key] - object_position[key]) ** 2 for key in ['x', 'z']]))
    return sorted_positions

class Node:

    def __init__(self, x, y, parent=None):
        self.x = x
        self.y = y
        self.parent = parent

    def __repr__(self):
        return str((self.x, self.y))

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y
ROW = [-1, 0, 0, 1]
COL = [0, -1, 1, 0]

def isValid(x, y, N, reachable_points, grid):
    if x < 0 or y < 0 or x >= N or (y >= N):
        return False
    val = grid[x][y]
    if val not in reachable_points.tolist():
        return False
    return True

def getPath(node, path=[]):
    if node:
        getPath(node.parent, path)
        path.append(node)

def findPath(matrix, x=0, y=0, target_pos=None, reachable_points=None, dont_check_reachable=False):
    matrix = matrix.tolist()
    N = len(matrix)
    q = deque()
    src = Node(x, y)
    q.append(src)
    visited = set()
    key = (src.x, src.y)
    visited.add(key)
    while q:
        curr = q.popleft()
        i = curr.x
        j = curr.y
        if i == target_pos[0] and j == target_pos[1]:
            path = []
            getPath(curr, path)
            return path
        for k in range(len(ROW)):
            x = i + ROW[k]
            y = j + COL[k]
            if isValid(x, y, N, reachable_points, matrix) or dont_check_reachable:
                next = Node(x, y, curr)
                key = (next.x, next.y)
                if key not in visited:
                    q.append(next)
                    visited.add(key)
    return None

def obj_is_blocked(taskUtil, src_obj_type):
    target_obj_type = taskUtil.failure_injection_params['target_obj_type']
    src_obj = next((obj for obj in taskUtil.controller.last_event.metadata['objects'] if obj['objectType'] == src_obj_type))
    src_obj_loc = src_obj['position']
    src_obj_loc = np.array([src_obj_loc['x'], src_obj_loc['y'], src_obj_loc['z']])
    target_obj = next((obj for obj in taskUtil.controller.last_event.metadata['objects'] if obj['objectType'] == target_obj_type))
    target_obj_loc = target_obj['position']
    target_obj_loc = np.array([target_obj_loc['x'], target_obj_loc['y'], target_obj_loc['z']])
    dist = np.linalg.norm(src_obj_loc - target_obj_loc)
    if dist < 0.3:
        e = taskUtil.controller.last_event
        x = e.metadata['agent']['position']['x']
        y = e.metadata['agent']['position']['y']
        z = e.metadata['agent']['position']['z']
        camera_world_xyz = torch.as_tensor([x, y, z])
        rotation = e.metadata['agent']['rotation']['y']
        horizon = e.metadata['agent']['cameraHorizon']
        pos_A = world_space_xyz_to_camera_space_xyz(torch.tensor(np.expand_dims(target_obj_loc, 0)).reshape(3, 1), camera_world_xyz, rotation, horizon).flatten()
        pos_B = world_space_xyz_to_camera_space_xyz(torch.tensor(np.expand_dims(src_obj_loc, 0)).reshape(3, 1), camera_world_xyz, rotation, horizon).flatten()
        cam_arr = pos_B - pos_A
        norm_vector = cam_arr / np.linalg.norm(cam_arr)
        if norm_vector[2] > 0.75:
            print(f'[INFO] {src_obj_type} is blocked.')
            return True
        else:
            print(f'[INFO] {src_obj_type} is not blocked.')
            return False
    return None

def save_data(task, e, save_metadata=True, replan=False, summarize=True):
    task.counter += 1
    if replan:
        folder = 'recovery'
    else:
        folder = 'thor_tasks'
    if not os.path.exists(f'{task.repo_path}/{task.specific_folder_name}/object_metadata'):
        os.system(f'mkdir -p {task.repo_path}/{task.specific_folder_name}/object_metadata')
    if not os.path.exists(f'{task.repo_path}/{task.specific_folder_name}/ego_img'):
        os.system(f'mkdir -p {task.repo_path}/{task.specific_folder_name}/ego_img')
    if save_metadata:
        json_dump(e.metadata['objects'], f'{task.repo_path}/{task.specific_folder_name}/object_metadata/step_' + str(task.counter) + '.json')
    rgb = e.frame
    if rgb is not None and hasattr(rgb, 'shape'):
        plt.imsave(f'{task.repo_path}/{task.specific_folder_name}/ego_img/img_step_' + str(task.counter) + '.png', np.asarray(rgb, order='C'))
    if not summarize:
        return
    memory_method = os.environ.get('MEMORY_METHOD', 'flat').lower()
    if memory_method == 'none':
        return
    try:
        if not hasattr(task, 'memory_summariser'):
            from memory_creation import create_memory_summariser
            if hasattr(task, 'memory_method'):
                memory_method = task.memory_method.lower()
            flat_summaries_dir = f'{task.repo_path}/{task.specific_folder_name}/flat_summaries'
            shared_llm = task.shared_llm_wrapper
            task.memory_summariser = create_memory_summariser(method=memory_method, output_dir=flat_summaries_dir, llm_wrapper=shared_llm)
            print(f'[INFO] Creating Memory Summariser (method: {memory_method})')
        real_action_info = extract_real_action_info(task, task.counter)
        action_result = {'success': e.metadata.get('lastActionSuccess', True), 'action': real_action_info['action'], 'action_type': real_action_info['action_type'], 'error': e.metadata.get('errorMessage', '') if not e.metadata.get('lastActionSuccess', True) else ''}
        actions_history = []
        if hasattr(task, 'actions_history'):
            actions_history = task.actions_history
        object_transitions = transition_detector(e.metadata, getattr(task, 'previous_metadata', None))
        for transition in object_transitions:
            if transition['transition_type'] == 'picked_up_by_robot':
                actual_action = {'action': f"pick_up({transition['object']})", 'success': True, 'step': task.counter, 'objects_involved': [transition['object']]}
                actions_history.append(actual_action)
                print(f"[DEBUG] Added successful pick_up to history: {transition['object']}")
            elif transition['transition_type'] == 'released_by_robot':
                actual_action = {'action': f"release({transition['object']})", 'success': True, 'step': task.counter, 'objects_involved': [transition['object']]}
                actions_history.append(actual_action)
                print(f"[DEBUG] Added successful release to history: {transition['object']}")
        planned_action = {'action': real_action_info['action'], 'success': action_result.get('success', True), 'step': task.counter, 'objects_involved': real_action_info.get('objects', [])}
        actions_history.append(planned_action)
        task.actions_history = actions_history
        _summary_start = time.time()
        task.memory_summariser.generate_summary(metadata=e.metadata, step_counter=task.counter, taskUtil=task, previous_metadata=getattr(task, 'previous_metadata', None), action_result=action_result, action_info=real_action_info, actions_history=actions_history)
        _summary_dur = time.time() - _summary_start
        print(f'[TIMING] Step {task.counter} summarization: {_summary_dur:.2f}s')
        task.previous_metadata = e.metadata.copy()
        current_metadata = e.metadata
        previous_metadata = None
        if task.counter > 1:
            try:
                previous_file = f'{task.repo_path}/{task.specific_folder_name}/flat_summaries/step_{task.counter - 1}_flat_summary.json'
                with open(previous_file, 'r') as f:
                    previous_metadata = json.load(f)
            except Exception as ex:
                print(f'[INFO] Could not load previous step data: {ex}')
        transitions = transition_detector(current_metadata, previous_metadata)
        if transitions:
            print(f'[DEBUG] Step {task.counter}: Detected {len(transitions)} transitions:')
            for t in transitions:
                print(f'  - {t}')
        else:
            print(f'[DEBUG] Step {task.counter}: No transitions detected')
    except Exception as e:
        print(f'[ERROR] Perception processing failed at step {task.counter}: {e}')
        import traceback
        traceback.print_exc()

def get_clean_minimal_metadata(event):
    pass

def generate_video(taskUtil, recovery_video, delete_images=False):
    if recovery_video:
        folder = 'recovery'
    else:
        folder = 'thor_tasks'
    folder_name = taskUtil.specific_folder_name
    if not folder_name:
        folder_name = os.path.basename(taskUtil.repo_path.rstrip('/'))
    img_path = f'{taskUtil.repo_path}/{taskUtil.specific_folder_name}/ego_img/'.replace('//', '/')
    task_video_dir = f'{taskUtil.repo_path}/{taskUtil.specific_folder_name}/video'.replace('//', '/')
    os.makedirs(task_video_dir, exist_ok=True)
    video_filename = f'{folder_name}.mp4'
    video_path = f'{task_video_dir}/{video_filename}'
    save_path = f'{taskUtil.repo_path}/{taskUtil.specific_folder_name}/'
    if not os.path.isdir(img_path):
        print(f'[INFO] No ego_img directory found, skipping video generation')
        return
    l = os.listdir(img_path)
    lsorted = sorted(l, key=lambda x: int(os.path.splitext(x)[0].split('_')[-1]))
    if len(lsorted) > 0 and (not recovery_video):
        print(f'Saving video to: {video_path}')
        with imageio.get_writer(video_path, mode='I', fps=1) as writer:
            for filename in lsorted:
                img = PIL.Image.open(img_path + filename).convert('RGB')
                writer.append_data(np.array(img))
        print(f'Video saved: {video_path}')
    if delete_images:
        print('Warning!! Deleting ego images')
        time.sleep(2)
        os.system(f'rm -r {taskUtil.repo_path}/{taskUtil.specific_folder_name}/ego_img/')
    '\n    # Add sound\n    sounds = taskUtil.sounds\n    print("sounds: ", sounds)\n    sound_lis = []\n    for key, val in sounds.items():\n        start_time = key\n        audio = AudioFileClip(SOUND_PATH + val)\n        sound_lis.append(audio.set_start(start_time))\n    if len(sound_lis) > 0:\n        clip = VideoFileClip(save_path + "original-video.mp4")\n        audio = CompositeAudioClip(sound_lis)\n        audio = audio.set_duration(clip.duration)\n        clip.audio = audio\n        os.system(f"rm {save_path}original-video.mp4")\n        clip.write_videofile(save_path + \'original-video.mp4\', audio_codec=\'aac\')\n    '
