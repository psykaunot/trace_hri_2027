from utils.global_constants import prompts_file
from utils.serialization_utils import json_load


class LLMReasoners:
    def __init__(self,llm_wrapper):
        self.llm_wrapper =llm_wrapper
        self.reasoning_agents = json_load(prompts_file)['reasoning-agents']

class FailureRecoveryClassifer(LLMReasoners):
    """
    Handles the classification of failures in plan execution using a provided
    large language model (LLM).

    :ivar reasoning_agents: Stores configurations for reasoning agents. This includes template
        systems and user-specific templates required for generating prompts.
    :type reasoning_agents: dict
    :ivar llm_wrapper: An abstraction layer for interacting with the underlying large language model.
    :type llm_wrapper: object
    """
    def __init__(self, llm_wrapper):
        super().__init__(llm_wrapper)

    def classify_failure(self, nl_instruction,plan, world_model,robot_state, failed_step, failure_cause):
        """

        :param nl_instruction:
        :param plan:
        :param world_model:
        :param failed_step:
        :param failure_cause:
        :return:
        """
        replacements = {
            '[NL_INSTRUCTION]': nl_instruction,
            '[PLAN]': plan,
            '[GLOBAL_OBJECTS]': str(world_model),
            '[ROBOT_STATE]': str(robot_state),
            '[FAILED_STEP]': failed_step,
            '[FAILURE_CAUSE]': failure_cause
        }
        prompt = self.prepare_prompt(replacements,
                                     agent=self.reasoning_agents['failure-recovery-classifier'])
        response = self.llm_wrapper.run(prompt)

        out_dict = {}
        for line in response.split('\n'):
            line_s = line.strip()
            lower = line_s.lower()
            if lower.startswith('classification:'):
                out_dict['classification'] = line_s.split(':', 1)[1].strip()
            elif lower.startswith('reasoning:'):
                out_dict['reasoning'] = line_s.split(':', 1)[1].strip()

        # Fallback: scan full response text when structured lines are missing
        if 'classification' not in out_dict:
            low = response.lower()
            if 'classification: true' in low or 'classification:true' in low:
                out_dict['classification'] = 'True'
            elif 'classification: false' in low or 'classification:false' in low:
                out_dict['classification'] = 'False'
            else:
                # Default to robot-recoverable so replanning can attempt a fix
                print(f"[WARN] classify_failure: no Classification found, defaulting to robot-recoverable")
                out_dict['classification'] = 'True'

        print(f"[RECOVERY] classification={out_dict.get('classification')} reasoning={out_dict.get('reasoning','')[:80]}")
        return out_dict

    def prepare_prompt(self, replacements, agent):
        prompt = {'system': agent['template-system']}
        user_template = agent['template-user']

        for k, v in replacements.items():
            user_template = user_template.replace(k, v)

        prompt['user'] = user_template
        #print(prompt)
        return prompt
