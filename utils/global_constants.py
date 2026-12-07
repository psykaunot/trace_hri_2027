############## Paths ####################
import os
# Get the repository root (parent of utils directory)
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
root_dir = repo_root
repo_path = repo_root
data_path = os.path.join(repo_root, 'data')
prompts_file = os.path.join(repo_root, 'LLM_utils', 'prompts.json')

################### Flags
BREAK_ON_DROP = True
BREAK_ON_DROP_OBJECTS = ["Egg"]


####################### Thor constants ######################
visibilityDistance=1.0 #meters
gridSize=0.25
renderDepthImage=True
renderInstanceSegmentation=True
width=960
height=960
fieldOfView=60 #todo Default was 60. Need to change projection params?
maxmoveMagnitude = 5
#############################################################


all_action_primitives = [
    'navigate_to_obj','crouch','stand', # navigation
    'put_on', 'put_in', 'pick_up', # object pick and place
    'toggle_on', 'toggle_off', # toggle actions
    'open_obj', 'close_obj', 'pour', # high-level object interactions
    'slice_obj', 'crack_obj', # object transformation
    'directional_push','pull_obj' # low-level physical actions
]
physical_args = ['moveMagnitude','pushAngle']