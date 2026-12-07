import re
from typing_extensions import override
from utils.global_constants import prompts_file
from utils.serialization_utils import json_load


class LLMPlanner:
    def __init__(self,llm_wrapper):
        self.llm_wrapper =llm_wrapper
        self.planning_agents = json_load(prompts_file)['planning_agents']

    def decompose_task(self,nl_instruction, world_model):

        replacements = {
            '[NL_INSTRUCTION]': nl_instruction,
            '[GLOBAL_OBJECTS]': str(world_model)
        }

        prompt = self.prepare_prompt(replacements, agent=self.planning_agents['planner'])
        response = self.llm_wrapper.run(prompt)

        if not response:
            return []

        # ground LLM generated actions to sim actions
        # todo use transformer LM to translate

        pattern = r'^\d+\.\s*(\(.*?\))'
        steps = re.findall(pattern, response, re.MULTILINE)

        if not steps:
            # Try unnumbered format as fallback
            pattern = r'\(.*?\)'
            steps = re.findall(pattern, response)

        return steps

    def prepare_prompt(self, replacements, agent):
        #todo add planner with better world state
        prompt = {'system': agent['template-system']}
        user_template = agent['template-user']

        for k, v in replacements.items():
            user_template = user_template.replace(k, v)

        prompt['user'] = user_template
        return prompt

class LLMPlannerWithLocations(LLMPlanner):
    def __init__(self, llm_wrapper):
        super().__init__(llm_wrapper)

    @override
    def decompose_task(self,nl_instruction, world_model):
        replacements= {
            '[NL_INSTRUCTION]': nl_instruction,
            '[GLOBAL_OBJECTS]': str(world_model)
        }
        prompt = self.prepare_prompt(replacements,
                                     agent=self.planning_agents['planner-object-locations'])
        response = self.llm_wrapper.run(prompt)

        # ground LLM generated actions to sim actions
        # todo use transformer LM to translate

        pattern = r'^\d+\.\s*(\(.*?\))'
        steps = re.findall(pattern, response, re.MULTILINE)

        return steps

    def replan(self,nl_instruction,old_plan, world_model,robot_state, failed_step, failure_cause):
        replacements = {
            '[NL_INSTRUCTION]': nl_instruction,
            '[OLD_PLAN]':old_plan,
            '[GLOBAL_OBJECTS]': str(world_model),
            '[ROBOT_STATE]': str(robot_state),
            '[FAILED-ACTION]': failed_step,
            '[FAIL-CAUSE]': failure_cause
        }
        prompt = self.prepare_prompt(replacements,
                                     agent=self.planning_agents['replanner'])
        response = self.llm_wrapper.run(prompt)


        pattern = r'^\d+\.\s*(\(.*?\))'
        steps = re.findall(pattern, response, re.MULTILINE)

        if not steps:
            # unnumbered format
            pattern = r'\(.*?\)'
            steps = re.findall(pattern, response)

        return steps

if __name__=='__main__':
    from LLM_utils.gemni_wrapper import GeminiWrapper
    from thor_utils.controller_utils import MetaController

    llm_wrapper = GeminiWrapper()
    planner = LLMPlannerWithLocations(llm_wrapper)
    mc = MetaController(scene_name='FloorPlan16')

    #global_objects = mc.get_object_list()
    global_objects = mc.get_objects_and_locations()
    print(global_objects)
    nl_instruction='Prepare the dinner table'
    plan = planner.decompose_task(nl_instruction,world_model=global_objects)
    print(plan)
    mc.default_scenario(nl_instruction)
    mc.execute_plan(plan, planner)


