"""
CoTExplainer: Chain-of-Thought prompting with all data upfront

This implementation loads all flat memory data upfront and encourages
explicit step-by-step reasoning before answering. The LLM shows its thinking
process but does not use tools.
"""
import json
import yaml
import sys
import os
from pathlib import Path
from collections import Counter

class CoTExplainer:

    def __init__(self, llm_wrapper, summaries_dir: str, action_log: str=None):
        self.llm_wrapper = llm_wrapper
        self.summaries_dir = Path(summaries_dir)
        self.action_log = action_log or ''
        self.prompts = self._load_prompts()
        self.all_memory_data = self._load_all_memory()
        self.conversation_history = []

    def _load_prompts(self) -> dict:
        prompt_file = Path(__file__).parent / 'prompt_cot.yaml'
        with open(prompt_file, 'r') as f:
            return yaml.safe_load(f)

    def _load_all_memory(self) -> str:
        """Load memory data (native flat formats)"""
        summary_files = sorted(self.summaries_dir.glob('step_*_flat_summary.json'))
        if not summary_files:
            return 'No memory data available'
        memory_parts = []
        for file_path in summary_files:
            try:
                step_number = int(file_path.stem.split('_')[1])
                with open(file_path, 'r') as f:
                    data = json.load(f)
                flat_sum = data.get('flat_summary', {})
                flat_raw = flat_sum.get('raw_data', {})
                main_summary = flat_sum.get('llm_summary', '')
                task_goal = flat_raw.get('task_goal', '')
                verified_actions = flat_raw.get('verified_actions', [])
                action_context = flat_raw.get('action_context', {})
                action_type = action_context.get('action_attempted', '')
                action_success = action_context.get('action_success', False)
                plan_context = flat_raw.get('plan_context', {})
                failure_context = flat_raw.get('failure_context', {})
                task_done = flat_raw.get('task_completed')
                task_status = flat_raw.get('task_status', '')
                step_summary = f'Step {step_number}:\n'
                if task_goal:
                    step_summary += f'Task Context: {task_goal}\n'
                if main_summary:
                    step_summary += f'Summary: {main_summary}\n'
                if verified_actions:
                    action_counts = Counter((a.get('action', '') for a in verified_actions))
                    actions_str = ', '.join((f'{act} x{cnt}' for (act, cnt) in action_counts.most_common(5)))
                    step_summary += f'Actions: {actions_str}\n'
                if action_type:
                    status = 'succeeded' if action_success else 'failed'
                    step_summary += f'Action: {action_type} - {status}\n'
                if plan_context and plan_context.get('plan_info'):
                    plan_content = plan_context.get('plan_info', {}).get('plan_content', '')
                    if plan_content:
                        step_summary += f'Plan: {plan_content[:200]}\n'
                if failure_context:
                    step_summary += f'Failure Context: {str(failure_context)[:100]}\n'
                if task_done is not None:
                    step_summary += f"Task Status: {task_status or ('completed' if task_done else 'not completed')}\n"
                memory_parts.append(step_summary)
            except (ValueError, IndexError, json.JSONDecodeError) as e:
                continue
        if not memory_parts:
            return 'No valid memory data'
        all_memory = '\n'.join(memory_parts[-10:])
        return all_memory

    def generate_explanation(self, question: str, context_type: str='general', goal: str=None):
        """Generate explanation using Chain-of-Thought reasoning"""
        if not self.all_memory_data or self.all_memory_data == 'No memory data available':
            return "I don't recall anything about that."
        conversation_context = ''
        if self.conversation_history:
            conversation_context = '\n\nPrevious conversation:\n'
            for (i, qa) in enumerate(self.conversation_history[-3:], 1):
                conversation_context += f"Q{i}: {qa['question']}\nA{i}: {qa['answer']}\n"
        system_prompt = self.prompts.get('system_prompt', '')
        user_prompt_template = self.prompts.get('user_prompt_template', '')
        memory_context = self.all_memory_data[:1700]
        if self.action_log:
            memory_context = f'ACTION LOG (ground truth):\n{self.action_log}\n\nMEMORY DATA:\n{memory_context}'
        user_prompt = user_prompt_template.format(question=question, memory_data=memory_context, conversation_context=conversation_context)
        try:
            response = self.llm_wrapper.run({'system': system_prompt, 'user': user_prompt}, temperature=0.0, skip_cleaning=True)
            response = self._extract_answer_from_cot(response)
            response = self._postprocess_cleanup(response)
            if len(response.strip()) < 10:
                return "I don't recall enough details about that."
            self.conversation_history.append({'question': question, 'answer': response})
            if len(self.conversation_history) > 3:
                self.conversation_history = self.conversation_history[-3:]
            return response
        except Exception as e:
            raise ValueError(f'CoT explanation generation failed: {str(e)}')

    def _strip_meta_leak(self, text: str) -> str:
        """Remove sentences that are leaked meta-reasoning (without think tags).
        Uses common patterns plus model-specific patterns keyed by MODEL_FAMILY env var."""
        import re
        common_patterns = ['(?i)^the answer should\\b', '(?i)^so the answer\\b', '(?i)^so perhaps the answer\\b', '(?i)^make sure to\\b', '(?i)^avoid any\\b', '(?i)^let me (think|reason|analyze)\\b', '(?i)^I should\\b', "(?i)\\bthe user\\'s previous\\b", '(?i)\\bI should follow that\\b', '(?i)^okay[,;]?\\s+so\\b', '(?i)^alright[,;]?\\s+so\\b', '(?i)^okay[,;]?\\s+I need to\\b', '(?i)^alright[,;]?\\s+I need to\\b', '(?i)^I need to figure out\\b', '(?i)\\bthe user is asking\\b', '(?i)\\bthe user(\\s+\\w+)?\\s+wants?\\b', '(?i)\\bI need to figure out\\b', '(?i)^so I need to\\b', '(?i)^let me (start|go|look|break|examine|check|review)\\b', '(?i)^from the (memory|log|action|data|retrieved|provided)\\b', '(?i)^looking at\\b', '(?i)^they provided\\b', '(?i)^based on the (memory|log|action|data|retrieved|provided)\\b', '(?i)^now[,;]?\\s+(let me|I)\\b', '(?i)^so[,;]?\\s+the (robot|system|agent)\\b', "(?i)^first[,;]?\\s+(let me|I need to|I\\'ll)\\b"]
        model_patterns = {'qwen3': ['(?i)\\bThe user mentioned\\b', '(?i)\\bI remember from the\\b', '(?i)\\bin the, it mentions\\b', '(?i)^Wait, the\\b'], 'deepseek': ['(?i)^The planner selected\\b', "(?i)^The user\\'s goal was\\b", '(?i)^The log shows\\b', '(?i)^The user provided\\b'], 'gptoss': ['(?i)^The planner selected\\b', '(?i)^The action log shows\\b', '(?i)^From the previous conversation\\b', '(?i)^I followed a plan that\\b'], 'magistral': ['(?i)^I need to explain\\b', "(?i)^I don\\'t have evidence of\\b", '(?i)\\bThe user mentioned\\b', '(?i)^The user also provided\\b']}
        family = os.environ.get('MODEL_FAMILY', '')
        meta_patterns = common_patterns + model_patterns.get(family, [])
        sentences = re.split('(?<=[.!?])\\s+', text)
        kept = []
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            if any((re.search(p, s) for p in meta_patterns)):
                continue
            kept.append(s)
        return ' '.join(kept)

    def _extract_answer_from_cot(self, raw_response: str) -> str:
        """Extract final answer from Chain-of-Thought response"""
        import re
        text = re.sub('<think>.*?</think>', '', raw_response, flags=re.DOTALL).strip()
        text = re.sub('<think>.*', '', text, flags=re.DOTALL | re.IGNORECASE).strip()
        text = re.sub('</?think[^>]*>', '', text, flags=re.IGNORECASE).strip()
        if not text and '<think>' in raw_response.lower():
            think_content = re.sub('</?think[^>]*>', '', raw_response, flags=re.IGNORECASE).strip()
            sentences = [s.strip() for s in re.split('[.!?]\\s+', think_content) if len(s.strip()) > 20]
            if sentences:
                text = sentences[-1].rstrip('.') + '.'
        text = self._strip_meta_leak(text)
        if 'ANSWER:' in text:
            parts = text.split('ANSWER:')
            if len(parts) > 1:
                text = parts[-1].strip()
        elif 'Answer:' in text:
            parts = text.split('Answer:')
            if len(parts) > 1:
                text = parts[-1].strip()
        else:
            sentences = text.split('\n')
            non_reasoning = []
            for sent in sentences:
                if not any((marker in sent.lower() for marker in ['let me think', 'step 1:', 'step 2:', 'step 3:', 'first,', 'second,', 'third,', 'reasoning:', 'analysis:'])):
                    non_reasoning.append(sent)
            if non_reasoning:
                text = ' '.join(non_reasoning)
        text = re.sub('^(ANSWER|Answer|Response|Final answer):\\s*', '', text, flags=re.IGNORECASE)
        text = re.sub('-\\d+\\b', '', text)
        text = re.sub('\\s+', ' ', text).strip()
        if text and (not text.endswith(('.', '!', '?'))):
            text += '.'
        return text

    def _postprocess_cleanup(self, response: str) -> str:
        """
        Clean technical artifacts and enforce 2-3 sentence limit.
        Removes technical terms, data structure labels, and converts to natural language.
        """
        import re
        text = response.strip()
        technical_labels = ['TASK_GOAL:', 'TASK_CONTEXT:', 'Task Context', 'Task context', 'ACTION_SEQUENCE:', 'Action Sequence', 'Action sequence', 'END_STATE_FACTS:', 'End State Facts', 'End state facts', 'EPISODE_OUTCOME:', 'Episode Outcome', 'Episode outcome', 'SUBGOAL_PROGRESSION:', 'Subgoal Progression', 'Subgoal progression', 'MEMORY_RETRIEVAL:', 'STEP_FALLBACK:', 'FAILURE_CONTEXT:', 'Direct:', 'Goal:', 'Why:', 'Evidence:', 'Status:', 'Goal + status:']
        for label in technical_labels:
            text = re.sub(f'{re.escape(label)}[^.]*?(?=\\.|$)', '', text, flags=re.IGNORECASE)
        text = re.sub('\\b(Direct|Goal|Why|Evidence|Status):\\s*\\1:\\s*', '\\1: ', text, flags=re.IGNORECASE)
        text = re.sub('\\bearlier:\\s*', '', text, flags=re.IGNORECASE)
        text = re.sub('\\s*-\\s*(?=\\w)', ' ', text)
        text = re.sub('\\bunknown\\b', '', text, flags=re.IGNORECASE)
        text = re.sub('Evidence bullets?:\\s*', '', text, flags=re.IGNORECASE)
        text = re.sub('Evidence:\\s*', '', text, flags=re.IGNORECASE)
        technical_phrases = ['\\bsucceeded instances\\b', '\\bfailed instances\\b', '\\battempt count[s]?\\b', '\\bnavigat(?:e|ed) count\\b', '\\btoggle count\\b', '\\bverified actions?\\b', '\\bNo verified actions found\\b', '\\bunknown\\s*(?:location|state)\\b', '\\bpot_on_burner\\b', '\\bburner_on\\b', '\\bspatial data\\b', '\\brecorded actions?\\b', '\\bretrieved data\\b', '\\bexplicitly states?\\b', '\\bNavigation to obj\\b', '\\bsucceeded \\d+ times\\b']
        for phrase in technical_phrases:
            text = re.sub(phrase, '', text, flags=re.IGNORECASE)
        action_replacements = {'\\btoggle_on\\b': 'turned on', '\\btoggle_off\\b': 'turned off', '\\btoggled\\s+["\\\']?on["\\\']?\\b': 'turned on', '\\btoggled\\s+["\\\']?off["\\\']?\\b': 'turned off', '\\btoggled\\b': 'turned', '\\bpick_up\\b': 'picked up', '\\bput_on\\b': 'placed on', '\\bput_down\\b': 'put down', '\\bnavigate_to_obj\\b': 'went to', '\\bnavigate to obj\\b': 'went to', '\\bopen_obj\\b': 'opened', '\\bclose_obj\\b': 'closed'}
        for (pattern, replacement) in action_replacements.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        text = re.sub('["\\\']on["\\\']', 'on', text)
        text = re.sub('["\\\']off["\\\']', 'off', text)
        text = re.sub('\\s+', ' ', text)
        text = re.sub('\\s+([.,!?])', '\\1', text)
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        text = '. '.join(sentences)
        if text and (not text.endswith(('.', '!', '?'))):
            text += '.'
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if len(sentences) > 3:
            text = '. '.join(sentences[:3]) + '.'
        elif len(sentences) == 1:
            text = sentences[0] + '.'
        else:
            text = '. '.join(sentences) + '.'
        return text.strip()

    def explain_action(self, step_number, action_details=None):
        question = f'What happened at that point?'
        if action_details:
            question += f' About: {action_details}'
        return self.generate_explanation(question)

    def explain_failure(self, step_number):
        question = 'What went wrong?'
        return self.generate_explanation(question)

    def explain_sequence(self, start_step, end_step):
        question = 'What happened during that time?'
        return self.generate_explanation(question)
