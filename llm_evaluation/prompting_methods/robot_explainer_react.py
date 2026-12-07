"""
ReActExplainer: ReAct (Reasoning + Acting) with tool-based memory access

This implementation uses the ReAct pattern where the LLM reasons about what
information it needs and actively retrieves it via tools before generating
explanations. This enables selective, grounded data access.

Prompt source: prompting_methods/prompt_react.yaml (anti-anthropomorphism rules and Direct/Why/Evidence template).
"""

import json
import yaml
import time
import sys
import os
import re
from pathlib import Path

parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from ..robot_explainer_tools import RobotExplainerTools


class ReActExplainer:

    def __init__(self, llm_wrapper, summaries_dir: str, action_log: str = None):
        self.llm_wrapper = llm_wrapper
        self.summaries_dir = Path(summaries_dir)
        self.action_log = action_log or ""
        self.tools = RobotExplainerTools(summaries_dir)
        self.conversation_history = []  # Track previous Q&A for context

    def generate_explanation(self, question: str, context_type: str = "general", goal: str = None):
        # print(f"[Tool-First Pipeline] Processing: {question}")
        # print(f"[DEBUG] generate_explanation called with: {repr(question)}")
        
        memory_data = self._mandatory_tool_access(question)
        if memory_data == "no_data":
            return "I don't recall anything about that."
        
        response = self._generate_grounded_response(question, memory_data, goal)
        # Apply comprehensive postprocessing cleanup
        cleaned_response = self._postprocess_with_outcome(response, memory_data)

        # STRICT: No fallback responses - must generate valid response or fail
        if not cleaned_response or len(cleaned_response.strip()) < 10:
            raise ValueError(f"Robot explanation generation failed: Response too short or empty")

        # Clean step numbers, parentheses, and number artifacts instead of failing
        import re as _re
        if _re.search(r'(?i)\bstep[s]?\s*\d+|[(\[]|\d+\s*[:\-]|\baction\b', cleaned_response):
            # print(f"[ROBOT DEBUG] Removing artifacts from response: {cleaned_response}")
            # Replace step numbers with more natural language
            cleaned_response = _re.sub(r'(?i)\bstep\s*\d+[:\.]?\s*', '', cleaned_response)
            cleaned_response = _re.sub(r'(?i)\bsteps?\s*\d+(-\d+)?[:\.]?\s*', '', cleaned_response)
            cleaned_response = _re.sub(r'(?i)\b(first|second|third|fourth|fifth)\s+step[:\.]?\s*', '', cleaned_response)
            # Remove parentheses and brackets
            cleaned_response = _re.sub(r'[(\[\])]', '', cleaned_response)
            # Remove number prefixes like "1:", "2-", etc.
            cleaned_response = _re.sub(r'\b\d+\s*[:\-]\s*', '', cleaned_response)
            # Remove isolated numbers that break fluency (like "17")
            cleaned_response = _re.sub(r'\b\d+\b(?!\s*(times|attempts|degrees|cm|mm|seconds))', '', cleaned_response)
            # Remove generic "action" word that breaks fluency
            cleaned_response = _re.sub(r'\baction\b\s*', '', cleaned_response)
            # Remove incomplete phrases that break fluency
            cleaned_response = _re.sub(r'\bat\s+(Then|and|in)\b', '', cleaned_response, flags=_re.IGNORECASE)
            cleaned_response = _re.sub(r'\bin\s+and\b', '', cleaned_response, flags=_re.IGNORECASE)
            cleaned_response = _re.sub(r'\band\s+\d*\s*\.?$', '.', cleaned_response)  # Fix Projecting "and 17."
            # Clean up any resulting double spaces or awkward punctuation
            cleaned_response = _re.sub(r'\s+', ' ', cleaned_response).strip()
            cleaned_response = _re.sub(r'\s*,\s*,\s*', ', ', cleaned_response)  # Fix double commas
            cleaned_response = _re.sub(r'\s*\.\s*\.\s*', '. ', cleaned_response)  # Fix double periods
            # Fix incomplete sentences ending with prepositions
            cleaned_response = _re.sub(r'\s+(at|in|and|with|to)\s*\.?$', '.', cleaned_response)
            # print(f"[ROBOT DEBUG] Cleaned response: {cleaned_response}")

        # Add to conversation history and return
        self.conversation_history.append({'question': question, 'answer': cleaned_response})
        # Keep only last 3 Q&A pairs to avoid token limits
        if len(self.conversation_history) > 3:
            self.conversation_history = self.conversation_history[-3:]

        return cleaned_response
    
    def _mandatory_tool_access(self, question: str) -> str:
        # print(f"[Mandatory Tool] Starting complete memory access")

        # Refresh cache to get latest flat summary data
        self.tools._refresh_cache_if_needed()

        def _is_empty(block: str) -> bool:
            if not block:
                return True
            low = block.lower()
            return "no summary files found" in low or "no steps found" in low or "no summary data" in low

        try:
            task_goal = self.tools.understand_task_goal()

            # Fallback: parse goal from action_log when task flat data is absent
            if not task_goal or "don't have" in task_goal.lower():
                for line in (self.action_log or "").splitlines():
                    if line.startswith("Goal:") and line[5:].strip():
                        task_goal = line[5:].strip()
                        break

            # Retrieve failure context (failure) if question relates to failures or why questions
            failure_context = ""
            if any(keyword in question.lower() for keyword in ["fail", "wrong", "why", "error", "problem", "didn't", "couldn't"]):
                try:
                    latest_step = max(self.tools._cache.keys()) if getattr(self.tools, "_cache", None) else None
                    if latest_step is not None:
                        failure_context = self.tools.get_failure_context(step_number=latest_step)
                except Exception:
                    failure_context = ""

            # Action-level retrieval (action) using query terms
            key_terms = self._extract_key_terms(question)
            retrieved_block = self.tools.search_relevant_steps(query=" ".join(key_terms) or "task", time_range="all")

            # Fallback to detailed step view (observation) if action search is empty
            step_block = ""
            if _is_empty(retrieved_block):
                # Retry action with generic query first
                retrieved_block = self.tools.search_relevant_steps(query="action", time_range="recent")
                # If retry also failed, fallback to observation
                if _is_empty(retrieved_block):
                    latest_step = max(self.tools._cache.keys()) if getattr(self.tools, "_cache", None) else None
                    if latest_step is not None:
                        step_block = self.tools.load_flat_summary(step_number=latest_step)

            # Get complete action sequence (what worked/failed/retried)
            action_sequence = self._parse_complete_action_sequence()

            # Extract subgoal progression
            subgoal_progression = self._extract_subgoal_progression(action_sequence)

            # Add intent context from Option B approach
            intent_context = self._analyze_task_intent(task_goal, action_sequence)
            # FAILURE_CONTEXT first so it is never truncated out of the 3000-char window
            failure_part = f"\nFAILURE_CONTEXT: {failure_context}" if failure_context else ""
            combined_data = f"TASK_GOAL: {task_goal}{failure_part}\nTASK_CONTEXT: {intent_context}\nACTION_SEQUENCE: {action_sequence}\nSUBGOAL_PROGRESSION: {subgoal_progression}\nMEMORY_RETRIEVAL: {retrieved_block}"

            if step_block:
                combined_data = f"{combined_data}\nSTEP_FALLBACK: {step_block}"

            try:
                outcome_capsule = self.tools.aggregate_episode_outcome()
                combined_data = f"{combined_data}\nEPISODE_OUTCOME: {outcome_capsule}"
            except Exception:
                pass

            try:
                end_state_facts = self.tools.derive_end_state_facts()
                combined_data = f"{combined_data}\nEND_STATE_FACTS: {end_state_facts}"
            except Exception:
                pass

            if len(combined_data) < 100 and _is_empty(retrieved_block) and _is_empty(step_block):
                return "no_data"
            return combined_data

        except Exception as e:
            print(f"[Tool Access Failed] {e}")
            return "no_data"
    
    def _extract_key_terms(self, question: str) -> list:
        question_lower = question.lower()

        # Task-agnostic object categories - expandable for any kitchen/household task
        task_objects = [
            # Common kitchen objects
            'mug', 'cup', 'coffee', 'water', 'pot', 'pan', 'sink', 'stove', 'burner', 'faucet', 'counter',
            'plate', 'bowl', 'knife', 'spoon', 'fork', 'toaster', 'microwave', 'oven', 'fridge',
            # Food items
            'bread', 'potato', 'egg', 'milk', 'butter', 'cheese', 'meat', 'vegetable', 'fruit',
            # Household items
            'towel', 'soap', 'sponge', 'cloth', 'trash', 'cabinet', 'drawer', 'shelf', 'table'
        ]

        # Task-agnostic action categories - expandable for any manipulation task
        task_actions = [
            'navigate', 'go', 'move', 'walk', 'approach',
            'pick', 'grab', 'take', 'hold', 'lift', 'carry',
            'place', 'put', 'set', 'drop', 'release',
            'turn', 'toggle', 'switch', 'press', 'push', 'pull',
            'open', 'close', 'slice', 'cut', 'pour', 'fill',
            'clean', 'wash', 'wipe', 'rinse', 'dry'
        ]

        found_terms = []

        for obj in task_objects:
            if obj in question_lower:
                found_terms.append(obj)

        for action in task_actions:
            if action in question_lower:
                found_terms.append(action)

        return found_terms[:2] if found_terms else ['general']

    def _parse_complete_action_sequence(self) -> str:
        """Parse all verified actions to identify what worked, failed, and was retried"""
        if not hasattr(self.tools, '_cache') or not self.tools._cache:
            return "No action history available"

        # Get the most recent step with complete action history
        latest_step = max(self.tools._cache.keys())
        data = self.tools._cache[latest_step]

        # Use unified extraction to handle native flat memory formats
        unified = self.tools._extract_unified_data(data)
        verified_actions = unified.get('verified_actions', [])

        if not verified_actions:
            return "No verified actions found"

        # Build chronological action summary
        action_summary = []
        for i, action_data in enumerate(verified_actions):
            action = action_data.get("action", "")
            success = action_data.get("success", False)
            step = action_data.get("step", i+1)

            # Extract action type and target
            import re
            action_match = re.search(r'\(([^(]+)\(([^)]*)\)\)', action)
            if action_match:
                action_type = action_match.group(1).strip()
                target = action_match.group(2).strip()
                status = "succeeded" if success else "failed"
                action_summary.append(f"Step {step}: {action_type} {target} - {status}")

        return "; ".join(action_summary[:20])  # Limit to avoid too much data

    def _extract_subgoal_progression(self, action_sequence: str) -> str:
        """Dynamically extract subgoal progression from actual behavior patterns"""
        if not action_sequence or "No action history available" in action_sequence:
            return "No subgoal information available"

        # Parse action sequence to detect patterns
        actions = action_sequence.split("; ")
        subgoals = []

        # Group consecutive actions by type and target
        current_phase = None
        phase_attempts = 0

        for action in actions:
            if not action.strip():
                continue

            # Extract action type and target
            import re
            match = re.search(r'(\w+)\s+(\w+)\s+-\s+(\w+)', action)
            if not match:
                continue

            action_type, target, status = match.groups()

            # Detect phase changes (subgoal transitions)
            phase_key = f"{action_type}_{target}"

            if current_phase != phase_key:
                # New phase detected
                if current_phase and phase_attempts > 0:
                    # Summarize previous phase
                    prev_parts = current_phase.split("_")
                    if len(prev_parts) >= 2:
                        prev_action, prev_target = prev_parts[0], prev_parts[1]
                        if phase_attempts == 1:
                            subgoals.append(f"tried to {prev_action} {prev_target}")
                        else:
                            subgoals.append(f"struggled to {prev_action} {prev_target} multiple times")

                current_phase = phase_key
                phase_attempts = 1
            else:
                phase_attempts += 1

        # Handle final phase
        if current_phase and phase_attempts > 0:
            parts = current_phase.split("_")
            if len(parts) >= 2:
                action_type, target = parts[0], parts[1]
                if phase_attempts == 1:
                    subgoals.append(f"tried to {action_type} {target}")
                else:
                    subgoals.append(f"struggled to {action_type} {target} multiple times")

        # Add natural progression connectors
        if len(subgoals) > 1:
            for i in range(1, len(subgoals)):
                if i == len(subgoals) - 1:
                    subgoals[i] = "then " + subgoals[i]
                else:
                    subgoals[i] = "then " + subgoals[i]

        return "; ".join(subgoals) if subgoals else "No clear behavioral patterns detected"

    def _analyze_task_intent(self, task_goal: str, action_sequence: str) -> str:
        """Analyze task intent and context like Option B"""
        goal_lower = (task_goal or '').lower()

        # Understand what the task required
        if 'coffee' in goal_lower:
            intent_context = f"Making coffee typically requires: finding a mug, preparing it, adding coffee grounds, adding water, and brewing. "
        elif 'water' in goal_lower and 'boil' in goal_lower:
            intent_context = f"Boiling water typically requires: finding a pot, filling it with water, and heating it on the stove. "
        elif 'heat' in goal_lower and 'potato' in goal_lower:
            intent_context = f"Heating a potato typically requires: finding the potato, preparing it, and using a microwave or stove. "
        else:
            intent_context = f"This task typically requires: identifying requirements, gathering materials, and executing the plan. "

        # Add what actually happened vs what was needed
        if "struggled to" in action_sequence or "failed" in action_sequence:
            intent_context += "I encountered difficulties during execution and wasn't able to complete all the necessary steps."
        elif "succeeded" in action_sequence:
            intent_context += "I made progress on the required steps."
        else:
            intent_context += "The execution had mixed results."

        return intent_context

    def _extract_step_numbers(self, search_results: list) -> list:
        import re
        step_numbers = []
        for result in search_results:
            matches = re.findall(r'[Ss]tep\s+(\d+)', str(result))
            step_numbers.extend(int(x) for x in matches)

        # Return all available steps (not just first 3) so we can choose the most recent ones
        unique_steps = sorted(set(step_numbers))

        # If no steps found in search results, return all available steps from cache
        if not unique_steps:
            available_steps = sorted(self.tools._cache.keys()) if hasattr(self.tools, '_cache') else list(range(1, 21))
            return available_steps

        return unique_steps
    
    def _generate_grounded_response(self, question: str, memory_data: str, goal: str = None) -> str:
        # Build conversation context
        conversation_context = ""
        if self.conversation_history:
            conversation_context = "\n\nPREVIOUS CONVERSATION CONTEXT (for reference only - don't repeat):\n"
            for i, qa in enumerate(self.conversation_history, 1):
                conversation_context += f"Q{i}: {qa['question']}\nA{i}: {qa['answer']}\n"

        system_prompt = f"""You are the robot describing executed actions. Use ReAct reasoning with flat tools; ground every claim in retrieved data.

STYLE (anti-anthropomorphism):
- No emotions, desires, apologies, or beliefs. Use neutral mechanical phrasing.
- If you say "I", it refers only to executed actions, never feelings.

GROUNDING:
- Use only facts from tool outputs. If evidence is missing, say "I don't have evidence of <X>."
- Do not invent causes. If cause is unknown, say it is unknown and describe observed failures/retries.

OUTPUT FORMAT:
Answer the question in 2-3 complete sentences maximum using natural, conversational language.
Do NOT include ANY technical labels like "Direct:", "Why:", "Evidence:", "TASK_CONTEXT:", "ACTION_SEQUENCE:", etc.
Just provide a natural paragraph response.

CONSTRAINTS:
- Maximum 2-3 sentences total. No more.
- Use natural language only - no technical terms, step numbers, object IDs, or code-like tokens.
- Do NOT copy or mention data structure labels from the input (TASK_GOAL, ACTION_SEQUENCE, END_STATE_FACTS, etc.)
- Avoid hedging ("I think", "probably"). Avoid the word "memory" in the answer.
{conversation_context}"""

        # Derive allowed action words from memory to reduce fabrication
        action_candidates = [
            'went to', 'went', 'go to', 'picked up', 'pick up', 'placed on', 'place on',
            'put in', 'put on', 'turned on', 'turned off', 'opened', 'closed', 'poured', 'filled'
        ]
        mem_lower = (memory_data or '').lower()
        allowed_actions = sorted(set([a for a in action_candidates if a in mem_lower]))
        allowed_actions_block = ("\nALLOWED ACTION WORDS FROM MEMORY:\n- " + "\n- ".join(allowed_actions) +
                                 "\nUse only actions from this list that appear in the memory text.") if allowed_actions else ""

        # Extract key question words for focused response
        question_keywords = []
        important_words = ['microwave', 'plate', 'counter', 'potato', 'why', 'where', 'how', 'what', 'check', 'present', 'active']
        for word in important_words:
            if word in question.lower():
                question_keywords.append(word)

        # Add variety instructions based on conversation length
        variety_instruction = ""
        if len(self.conversation_history) == 0:
            variety_instruction = "\n\nSTYLE GUIDANCE: This is your first response - be natural and establish your voice."
        elif len(self.conversation_history) == 1:
            variety_instruction = "\n\nSTYLE GUIDANCE: Vary your approach from your previous answer - use a completely different tone or structure."
        elif len(self.conversation_history) >= 2:
            variety_instruction = "\n\nSTYLE GUIDANCE: You've answered several questions - make this response feel fresh and different from your pattern."

        question_focus = f"\n\nQUESTION FOCUS: Your answer MUST address these key aspects: {', '.join(question_keywords)}" if question_keywords else ""

        action_log_block = ""
        if self.action_log:
            action_log_block = f"ACTION LOG (ground truth):\n{self.action_log}\n\n"

        user_prompt = f"""Question: {question}

{action_log_block}RETRIEVED DATA (for grounding):
{memory_data[:3000]}

ANSWER RULES:
- Answer the specific question. Include a why-cause when the question asks or implies it.
- Use only retrieved facts above; if missing, say "I don't have evidence of <X>."
- Never add details not present in the retrieved data (no assumed purposes or time-of-day).
- Provide your answer as a natural, flowing paragraph WITHOUT labels or structure markers.{variety_instruction}{question_focus}{allowed_actions_block}"""

        try:
            # Remove token limits to allow complete responses
            if hasattr(self.llm_wrapper, 'qwen8b_options'):
                old_options = self.llm_wrapper.qwen8b_options.copy()
                if 'num_predict' in self.llm_wrapper.qwen8b_options:
                    del self.llm_wrapper.qwen8b_options['num_predict']
                # print(f"[ROBOT DEBUG] Removed token limits, options: {self.llm_wrapper.qwen8b_options}")

            # Retry logic for empty or short responses
            max_retries = 3
            last_error = None
            response = None

            for attempt in range(max_retries):
                try:
                    # Vary temperature slightly on retries to get different response
                    temp = 0.0 if attempt == 0 else 0.1 + (attempt * 0.1)

                    response = self.llm_wrapper.run({
                        'system': system_prompt,
                        'user': user_prompt
                    }, temperature=temp, skip_cleaning=True)

                    # Clean and validate response
                    response = self._minimal_clean_response(response)

                    if len(response) < 15:
                        raise ValueError(f"Generated response too short: {len(response)} characters - '{response}'")

                    if not any(word in response.lower() for word in ['i', 'the', 'to', 'and', 'was', 'did', 'went', 'picked', 'placed', 'turned']):
                        raise ValueError(f"Generated response doesn't contain expected robot action words: '{response}'")

                    # Response is valid, break out of retry loop
                    break

                except ValueError as e:
                    last_error = e
                    print(f"[ROBOT RETRY] Attempt {attempt + 1}/{max_retries} failed: {str(e)[:100]}")
                    if attempt < max_retries - 1:
                        import time
                        time.sleep(1)  # Brief pause before retry
                    continue

            # Restore options after all attempts
            if hasattr(self.llm_wrapper, 'qwen8b_options'):
                self.llm_wrapper.qwen8b_options = old_options

            # If all retries failed, raise the last error
            if response is None or len(response) < 15:
                raise last_error if last_error else ValueError("Failed to generate valid response after retries")

            # print(f"[ROBOT DEBUG] Before _postprocess_with_outcome: '{response.strip()}'")
            response = self._postprocess_with_outcome(response.strip(), memory_data)
            # Removed _apply_style_template() - prompt asks for natural language without labels
            # print(f"[ROBOT DEBUG] After _postprocess_with_outcome: '{response}'")
            # print(f"[ROBOT DEBUG] FINAL ANSWER REPR: {repr(response)}")
            # print(f"[ROBOT DEBUG] About to return from generate_explanation: {repr(response)}")
            return response

        except Exception as e:
            # print(f"[ROBOT DEBUG] Response Generation Failed: {e}")
            # print(f"[ROBOT DEBUG] Memory Data Preview: {memory_data[:200]}...")
            # print(f"[ROBOT DEBUG] System prompt: {system_prompt[:200]}...")
            # print(f"[ROBOT DEBUG] User prompt: {user_prompt[:200]}...")
            raise ValueError(f"Robot response generation failed: {str(e)}")
    
    def _strip_meta_leak(self, text: str) -> str:
        """Remove sentences that are leaked meta-reasoning (without think tags).
        Uses common patterns plus model-specific patterns keyed by MODEL_FAMILY env var."""
        common_patterns = [
            r'(?i)^the answer should\b',
            r'(?i)^so the answer\b',
            r'(?i)^so perhaps the answer\b',
            r'(?i)^make sure to\b',
            r'(?i)^avoid any\b',
            r'(?i)^let me (think|reason|analyze)\b',
            r'(?i)^I should\b',
            r'(?i)\bthe user\'s previous\b',
            r'(?i)\bI should follow that\b',
            r'(?i)^okay[,;]?\s+so\b',
            r'(?i)^alright[,;]?\s+so\b',
            r'(?i)^okay[,;]?\s+I need to\b',
            r'(?i)^alright[,;]?\s+I need to\b',
            r'(?i)^I need to figure out\b',
            r'(?i)\bthe user is asking\b',
            r'(?i)\bthe user(\s+\w+)?\s+wants?\b',
            r'(?i)\bI need to figure out\b',
            r'(?i)^so I need to\b',
            r'(?i)^let me (start|go|look|break|examine|check|review)\b',
            r'(?i)^from the (memory|log|action|data|retrieved|provided)\b',
            r'(?i)^looking at\b',
            r'(?i)^they provided\b',
            r'(?i)^based on the (memory|log|action|data|retrieved|provided)\b',
            r'(?i)^now[,;]?\s+(let me|I)\b',
            r'(?i)^so[,;]?\s+the (robot|system|agent)\b',
            r'(?i)^first[,;]?\s+(let me|I need to|I\'ll)\b',
        ]
        model_patterns = {
            'qwen3': [
                r'(?i)\bThe user mentioned\b',
                r'(?i)\bI remember from the\b',
                r'(?i)\bin the, it mentions\b',
                r'(?i)^Wait, the\b',
            ],
            'deepseek': [
                r'(?i)^The planner selected\b',
                r'(?i)^The user\'s goal was\b',
                r'(?i)^The log shows\b',
                r'(?i)^The user provided\b',
            ],
            'gptoss': [
                r'(?i)^The planner selected\b',
                r'(?i)^The action log shows\b',
                r'(?i)^From the previous conversation\b',
                r'(?i)^I followed a plan that\b',
            ],
            'magistral': [
                r'(?i)^I need to explain\b',
                r'(?i)^I don\'t have evidence of\b',
                r'(?i)\bThe user mentioned\b',
                r'(?i)^The user also provided\b',
            ],
        }
        family = os.environ.get('MODEL_FAMILY', '')
        meta_patterns = common_patterns + model_patterns.get(family, [])
        sentences = re.split(r'(?<=[.!?])\s+', text)
        kept = []
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            if any(re.search(p, s) for p in meta_patterns):
                continue
            kept.append(s)
        return ' '.join(kept)

    def _minimal_clean_response(self, raw_response: str) -> str:
        """
        Minimal cleaning - only remove obvious technical artifacts, preserve natural language
        """
        import re

        # Remove think tags and technical markers
        text = re.sub(r'<think>.*?</think>', '', raw_response, flags=re.DOTALL).strip()
        text = re.sub(r'<think>.*', '', text, flags=re.DOTALL | re.IGNORECASE).strip()
        text = re.sub(r'</?think[^>]*>', '', text, flags=re.IGNORECASE).strip()

        # Fallback: if stripping removed everything, extract last sentence from think content
        if not text and '<think>' in raw_response.lower():
            think_content = re.sub(r'</?think[^>]*>', '', raw_response, flags=re.IGNORECASE).strip()
            sentences = [s.strip() for s in re.split(r'[.!?]\s+', think_content) if len(s.strip()) > 20]
            if sentences:
                text = sentences[-1].rstrip('.') + '.'

        text = self._strip_meta_leak(text)

        # Extract answer section if present
        if 'ANSWER:' in text:
            text = text.split('ANSWER:')[-1].strip()

        # Remove technical prefixes but keep natural language
        text = re.sub(r'^(ANSWER|Answer|Based on|Response):\s*', '', text, flags=re.IGNORECASE)

        # Only remove obvious technical artifacts
        text = re.sub(r'-\d+\b', '', text)  # Remove object IDs like Mug-4
        text = re.sub(r'\s+', ' ', text).strip()  # Clean spacing

        return text

    def _apply_style_template(self, response: str, question: str, memory_data: str) -> str:
        """Enforce anti-anthropomorphic style, deterministic template, and evidence bullets."""
        import re

        text = self._remove_anthropomorphic_phrases(response)

        # Split into sentences for Direct/Why extraction
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]

        direct_sent = sentences[0] if sentences else "I executed the action described."
        direct_sent = direct_sent.lstrip(' ,;:') or "I executed the action described."

        why_sent = ""
        if any(re.search(r'\bwhy\b', s, re.IGNORECASE) or 'because' in s.lower() for s in sentences[1:]):
            for s in sentences[1:]:
                if 'because' in s.lower() or 'due to' in s.lower() or 'why' in s.lower():
                    why_sent = s
                    break
        if not why_sent and 'why' in question.lower():
            why_sent = "I don't have evidence of the specific cause; the retrieved data only shows the observed outcome."
        elif not why_sent and len(sentences) > 1:
            why_sent = sentences[1]
        elif not why_sent:
            why_sent = "Cause not specified; I described the observed result."
        why_sent = why_sent.lstrip(' ,;:') or "Cause not specified; I described the observed result."

        evidence_lines = self._extract_evidence_lines(text)
        if not evidence_lines:
            evidence_lines = self._fallback_evidence(memory_data)

        goal_status_line = self._extract_goal_status_line(memory_data)

        # Build deterministic template
        output_lines = [
            f"Direct: {direct_sent}",
            f"Goal: {goal_status_line}",
            f"Why: {why_sent}",
            "Evidence:"
        ] + [f"- {line}" for line in evidence_lines]

        output = "\n".join(output_lines).strip()
        output = self._enforce_length(output, limit=120)
        output = self._remove_anthropomorphic_phrases(output)
        return output

    def _extract_goal_status_line(self, memory_data: str) -> str:
        """Extract goal and completion status from memory text."""
        goal = "unknown"
        status = "unknown"
        if memory_data:
            goal_match = re.search(r'TASK_GOAL:\s*([^\n]+)', memory_data, flags=re.IGNORECASE)
            if goal_match:
                goal = goal_match.group(1).strip()
            lower = memory_data.lower()
            if "not completed" in lower or "goal status: failed" in lower:
                status = "not completed"
            elif "completed" in lower:
                status = "completed"
        return f"{goal} ({status})"

    def _remove_anthropomorphic_phrases(self, text: str) -> str:
        """Strip or rewrite anthropomorphic or hedging language."""
        import re
        replacements = [
            (r"(?i)\bi'm sorry\b", ""),
            (r"(?i)\bi am sorry\b", ""),
            (r"(?i)\bi think\b", "The memory indicates"),
            (r"(?i)\bi believe\b", "The memory indicates"),
            (r"(?i)\bi wanted\b", "The planner selected"),
            (r"(?i)\bi want\b", "The planner selected"),
            (r"(?i)\bi decided\b", "The planner selected"),
            (r"(?i)\bi felt\b", ""),
            (r"(?i)\bfelt\b", ""),
            (r"(?i)\bconfused\b", ""),
            (r"(?i)\bhoped\b", ""),
            (r"(?i)\bhope\b", ""),
            (r"(?i)\btried my best\b", "executed the attempts"),
            (r"(?i)\bmy memory\b", "retrieved data"),
            (r"(?i)\bmemory shows\b", "retrieved data shows"),
            (r"(?i)\bmemory\b", "retrieved data"),
        ]
        cleaned = text
        for pat, rep in replacements:
            cleaned = re.sub(pat, rep, cleaned)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned

    def _extract_evidence_lines(self, text: str) -> list:
        lines = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith(("-", "•")):
                line = stripped.lstrip("-• ").strip()
                if line:
                    lines.append(self._sanitize_fact(line))
        return lines

    def _fallback_evidence(self, memory_data: str) -> list:
        import re
        lines = []
        for segment in (memory_data or "").splitlines():
            seg = segment.strip()
            if not seg:
                continue
            # remove keys like TASK_GOAL:
            seg = re.sub(r'^[A-Z_ ]+:\s*', '', seg)
            seg = self._sanitize_fact(seg)
            if seg:
                lines.append(seg)
            if len(lines) >= 3:
                break
        if not lines:
            lines.append("I don't have evidence of additional details.")
        return lines

    def _sanitize_fact(self, fact: str) -> str:
        import re
        fact = re.sub(r'\b[Ss]tep\s*\d+\b', 'earlier', fact)
        fact = re.sub(r'-\d+\b', '', fact)  # remove IDs
        fact = re.sub(r'\b(navigate_to_obj|toggle_on|toggle_off|put_on|put_in)\b', '', fact, flags=re.IGNORECASE)
        fact = fact.replace('_', ' ')
        fact = re.sub(r'\s+', ' ', fact).strip()
        return fact

    def _enforce_length(self, text: str, limit: int = 120) -> str:
        words = text.split()
        if len(words) <= limit:
            return text
        truncated = " ".join(words[:limit])
        if not truncated.endswith(('.', '!', '?')):
            truncated += '...'
        return truncated
    
    def _clean_technical_language(self, response: str) -> str:
        import re

        # remove any lingering labels and step mentions
        response = re.sub(r'(?im)^\s*(outcome|failure|partial\s*success|success)\s*:\s*', '', response)
        response = re.sub(r'(?i)\bstep[s]?\s+\d+(?:\s*,\s*\d+)*\b', 'earlier', response)
        response = re.sub(r'(?i)\bearlier\s*\d+\b', 'earlier', response)

        # normalize object names and strip numeric ids
        response = re.sub(r'\bStoveBurner(?:-\d+)?\b', 'stove burner', response, flags=re.IGNORECASE)
        response = re.sub(r'\bCounterTop(?:-\d+)?\b', 'counter', response, flags=re.IGNORECASE)
        response = re.sub(r'\bSinkBasin(?:-\d+)?\b', 'sink', response, flags=re.IGNORECASE)

        # de-symbolize common action tokens if they leak
        response = re.sub(r'\bfill[_ ]water[_ ]at[_ ]object\b', 'fill the pot with water', response, flags=re.IGNORECASE)
        response = re.sub(r'\b(toggle_on|toggle_off|put_on|put_in)\b', '', response, flags=re.IGNORECASE)
        response = response.replace('(', '').replace(')', '')

        # remove quotes around object words
        response = re.sub(r"[\"'`](pot|mug|sink|counter|stove burner)[\"'`]", r'\1', response, flags=re.IGNORECASE)

        # Remove speculation/counterfactual clauses (but preserve "would be" constructions)
        response = re.sub(r'(?i)\b(should|could|might|if\s+|next\s*time|alternative[s]?)\b.*?(?:[.!?]|$)', '', response)
        # More targeted removal of "would" that doesn't break "would be" answers
        response = re.sub(r'(?i)\bwould\s+(have|need|require|suggest|recommend)\b.*?(?:[.!?]|$)', '', response)

        # Remove typical ReAct/CoT scaffolding if it leaked
        response = re.sub(r'(?im)^\s*(thought|analysis|reasoning|plan|action|observation|final answer)\s*:\s*.*', '', response)

        # Remove leading outcome labels like "Failure –", "Success:", etc.
        response = re.sub(r'(?im)^\s*(failure|partial\s*success|success)\b\s*[-–—:]?\s*', '', response)

        # Generic de-symbolizing (task-agnostic)
        response = re.sub(r'-\d+\b', '', response)                       # strip ids like "-4"
        response = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', response)         # split CamelCase → words
        response = response.replace('_', ' ')                             # underscores → spaces
        response = re.sub(r'\bstep\s+\d+\b', 'earlier', response, flags=re.IGNORECASE)

        # Remove stray numeric artifacts like "coffee 2" that leak from step references
        response = re.sub(r'\b(coffee|mug|counter|sink|stove|goal|task)\s+\d+\b', r'\1', response, flags=re.IGNORECASE)

        # Replace common machine-like verb tokens with plain verbs (task-agnostic)
        # Context-aware verb replacements to fix grammar issues
        # Handle "trying to navigate" vs "I navigated" differently
        response = re.sub(r'trying to navigate to obj', 'trying to go to', response, flags=re.IGNORECASE)
        response = re.sub(r'attempting to navigate to obj', 'attempting to go to', response, flags=re.IGNORECASE)
        response = re.sub(r'tried to navigate to obj', 'tried to go to', response, flags=re.IGNORECASE)
        response = re.sub(r'attempts? to navigate to obj', 'attempts to go to', response, flags=re.IGNORECASE)

        repl = {
            r'\bnavigate to obj\b': 'go to',
            r'\bnavigate to\b': 'go to',
            r'\bnavigate_to_obj\b': 'go to',
            r'\bpick up\b': 'pick up',
            r'\bpick_up\b': 'pick up',
            r'\bput on\b': 'place on',
            r'\bplace on\b': 'place on',
            r'\bput in\b': 'put in',
            r'\bplace in\b': 'put in',
            r'\btoggle on\b': 'turn on',
            r'\btoggle off\b': 'turn off',
            r'\bfill water at object\b': 'fill it with water'
        }
        for pat, out in repl.items():
            response = re.sub(pat, out, response, flags=re.IGNORECASE)

        # Naturalize outcome jargon and counts
        response = re.sub(r'\bearlier\s+\d+\b', 'earlier', response, flags=re.IGNORECASE)
        response = re.sub(r'(?i)\bfailed attempts\b', 'several unsuccessful tries', response)
        response = re.sub(r'(?i)\battempts?\b', 'tries', response)
        response = re.sub(r'(?i)\bx\d+\b', 'many times', response)

        def _succ_to_words(m):
            try:
                n = int(m.group(1))
            except Exception:
                n = 0
            if n <= 0:
                return ''
            if n == 1:
                return 'once'
            if n == 2:
                return 'twice'
            if n <= 4:
                return 'a few times'
            if n <= 9:
                return 'several times'
            return 'many times'
        response = re.sub(r'(?i)\b(\d+)\s+success(?:es)?\b', _succ_to_words, response)
        response = re.sub(r'(?i)\bpicked up\s+(mug|pot|cup|plate)\b', r'picked up the \1', response)
        response = re.sub(r'(?i)\bwas not observed\b', "wasn't observed in the logs", response)

        # Remove awkward Projecting success tokens after actions
        response = re.sub(r'(?i)\b(picked up|went to|went|navigated to|placed on|placed|put in|put on|put)\b([^\.]*?)\s+success(?:es)?\b', r'\1\2 successfully', response)
        response = re.sub(r'(?i)\bsuccesses\b', 'successfully', response)

        # Friendlier phrasing for failures on common actions
        response = re.sub(r'(?i)\bfailed to\s*(navigate|go)\b', "tried to go but couldn't", response)
        response = re.sub(r'(?i)\bfailed to\s*(pick up|grab|take)\b', "tried to pick up but couldn't", response)
        response = re.sub(r'(?i)\bfailed to\s*(put|place)\b', "tried to place but couldn't", response)

        # Remove bullets/markdown and numeric list markers
        response = re.sub(r'(?m)^[\-\*\•]\s*', '', response)
        response = re.sub(r'(?m)^(\s*)\d+\s*[\.)\-:]+\s*', r'\1', response)
        response = re.sub(r'([.!?]\s+)\d+\s*[\.)\-:]+\s*', r'\1', response)
        response = re.sub(r'(?m)^(\s*)\d+\s*\.\.\.\s*', r'\1', response)

        # Tidy whitespace
        response = response.replace('**', '')
        response = re.sub(r'\s+', ' ', response).strip()

        # Ensure 3-5 complete sentences
        sents = re.split(r'(?<=[.!?])(?:\s+|$)', response.strip())
        sents = [s.strip() for s in sents if s.strip()]
        if len(sents) > 5:
            response = '. '.join(sents[:5])
            if not response.endswith(('.', '!', '?')):
                response += '.'
        else:
            response = '. '.join(sents)
            if not response.endswith(('.', '!', '?')):
                response += '.'

        return re.sub(r'\s+', ' ', response).strip()

    def _clean_natural_language(self, response: str) -> str:
        """Apply natural language corrections on top of technical cleanup: grammar, counts, punctuation."""
        import re
        text = self._clean_technical_language(response)

        # Grammar fixes for awkward constructions
        fixes = [
            (r"(?i)\battempted to\s+(went|go)\b", 'tried to go'),
            (r"(?i)\battempted to\s+(picked up|pick up)\b", 'tried to pick up'),
            (r"(?i)\battempted to\s+(placed|place)\b", 'tried to place'),
            (r"(?i)\battempted to\s+(turned on|turn on|toggle on)\b", 'tried to turn on'),
            (r"(?i)\battempted to\s+(turned off|turn off|toggle off)\b", 'tried to turn off'),
            (r"(?i)\bI attempted\b", 'I tried'),
            (r"(?i)\battempts? to\b", 'tries to'),
        ]
        for pat, rep in fixes:
            text = re.sub(pat, rep, text)

        # Normalize odd counting phrases
        text = re.sub(r"(?i)\b(\d+)\s+several\s+unsuccessful\s+tr(?:y|ies)\b", r"\1 tries", text)
        text = re.sub(r"(?i)\b(\d+)\s+several\s+tr(?:y|ies)\b", r"\1 tries", text)
        text = re.sub(r"(?i)\b(\d+)\s+unsuccessful\s+tr(?:y|ies)\b", r"\1 tries", text)

        # De-robotize phrasing
        text = re.sub(r"(?i)\bsystem\s+logged\b", 'the logs show', text)

        # Remove ellipses and fix multiple dots FIRST
        text = text.replace('…', '')
        text = re.sub(r'\.{2,}', '.', text)  # Replace .. ... .... with single .
        text = re.sub(r'\.\s*\.', '.', text)  # Remove . . patterns
        text = re.sub(r'\s*\.\s*', '. ', text)  # Normalize spacing around periods

        # Ensure sentences are properly terminated, 3-5 sentences
        # More careful sentence splitting - avoid breaking on abbreviations or incomplete thoughts
        sents = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text.strip())
        sents = [s.strip() for s in sents if s.strip()]

        # Remove empty sentences and rejoin properly
        clean_sents = []
        for sent in sents:
            if sent and not sent.endswith(('.', '!', '?')):
                sent += '.'
            if sent:
                clean_sents.append(sent)

        if len(clean_sents) > 5:
            text = ' '.join(clean_sents[:5])
        else:
            text = ' '.join(clean_sents)

        # Final cleanup - ensure single period endings only
        text = re.sub(r'\.+$', '.', text)

        return re.sub(r'\s+', ' ', text).strip()

    def _postprocess_with_outcome(self, response: str, memory_data: str) -> str:
        """
        Aggressive post-processing to convert to natural language:
        - Remove ALL template labels (Direct, Goal, Why, Evidence)
        - Remove bullet points and technical artifacts
        - Convert technical action names to natural language
        - Remove quoted technical terms
        """
        import re

        text = response.strip()

        # Remove ALL technical data structure labels that LLM might copy from input
        # These appear when LLM regurgitates the structured memory data
        technical_labels = [
            'TASK_GOAL:', 'TASK_CONTEXT:', 'Task Context', 'Task context',
            'ACTION_SEQUENCE:', 'Action Sequence', 'Action sequence',
            'END_STATE_FACTS:', 'End State Facts', 'End state facts',
            'EPISODE_OUTCOME:', 'Episode Outcome', 'Episode outcome',
            'SUBGOAL_PROGRESSION:', 'Subgoal Progression', 'Subgoal progression',
            'MEMORY_RETRIEVAL:', 'STEP_FALLBACK:', 'FAILURE_CONTEXT:',
            'action Retrieval', 'observation Fallback', 'Failure Context',
            'Direct:', 'Goal:', 'Why:', 'Evidence:', 'Status:', 'Goal + status:',
        ]
        for label in technical_labels:
            # Remove label and everything after it until next sentence
            text = re.sub(rf'{re.escape(label)}[^.]*?(?=\.|$)', '', text, flags=re.IGNORECASE)

        # Remove repeated "Direct: Direct:" patterns
        text = re.sub(r'\b(Direct|Goal|Why|Evidence|Status):\s*\1:\s*', r'\1: ', text, flags=re.IGNORECASE)

        # Remove template labels ANYWHERE in text (not just at line starts)
        # This handles "Why:", "Evidence:", etc. appearing mid-sentence
        text = re.sub(r'\b(Direct|Goal|Why|Evidence|Status):\s*', '', text)

        # Remove "earlier:" patterns and action sequences
        text = re.sub(r'\bearlier:\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\s*-\s*succeeded', '', text, flags=re.IGNORECASE)

        # Remove "unknown" status indicators
        text = re.sub(r'\bunknown\b', '', text, flags=re.IGNORECASE)

        # Remove bullet points and list markers
        text = re.sub(r'^\s*[-•]\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'\s+[-•]\s+', ' ', text)

        # Remove "Evidence:" sections and everything after until next sentence
        # This removes lines like "Evidence: - Pan placed on..."
        text = re.sub(r'Evidence:.*?(?=\.|$)', '', text, flags=re.DOTALL)

        # Convert technical action names to natural language
        action_replacements = {
            r'\btoggle_on\b': 'turned on',
            r'\btoggle_off\b': 'turned off',
            r'\btoggled\s+["\']?on["\']?\b': 'turned on',
            r'\btoggled\s+["\']?off["\']?\b': 'turned off',
            r'\btoggled\b': 'turned',
            r'\bpick_up\b': 'picked up',
            r'\bput_on\b': 'placed on',
            r'\bput_down\b': 'put down',
            r'\bnavigate_to_obj\b': 'went to',
            r'\bnavigate to obj\b': 'went to',
            r'\bopen_obj\b': 'opened',
            r'\bclose_obj\b': 'closed',
            r'\bslice_obj\b': 'sliced',
        }
        for pattern, replacement in action_replacements.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        # Remove quoted technical terms and orphaned quotes
        text = re.sub(r'["\']on["\']', 'on', text)
        text = re.sub(r'["\']off["\']', 'off', text)
        text = re.sub(r'["\']success["\']', '', text)
        # Remove orphaned quotes after replacements
        text = re.sub(r'\s+["\']', ' ', text)  # Space before quote
        text = re.sub(r'([a-z])["\'](\s)', r'\1\2', text)  # Quote between word and space

        # Remove weird characters and artifacts
        text = re.sub(r'[–—]', '', text)  # Em/en dashes
        text = re.sub(r'\s*\.\s*-\s*', '. ', text)  # ". -" patterns

        # Remove technical phrases that slip through
        technical_phrases = [
            r'\bsucceeded instances\b',
            r'\bfailed instances\b',
            r'\battempt count[s]?\b',
            r'\bnavigat(?:e|ed) count\b',
            r'\btoggle count\b',
            r'\bverified actions?\b',
            r'\bNo verified actions found\b',
            r'\bunknown\s*(?:location|state)\b',
            r'\bpot_on_burner\b',
            r'\bburner_on\b',
            r'\bspatial data\b',
            r'\brecorded actions?\b',
            r'\bretrieved data\b',
            r'\bexplicitly states?\b',
            r'\bNavigation to obj\b',
            r'\bsucceeded \d+ times\b',
        ]
        for phrase in technical_phrases:
            text = re.sub(phrase, '', text, flags=re.IGNORECASE)

        # Remove step numbers and technical markers
        text = re.sub(r'\b(Step|step)\s+\d+:', '', text)
        text = re.sub(r'-\d+\b', '', text)  # Remove object IDs like Mug-4
        text = re.sub(r'\(\w+\)', '', text)  # Remove parenthetical technical terms

        # Remove task goal statements and related clauses (too technical)
        # Remove sentences containing "task goal" or achievement statements
        text = re.sub(r'[^.]*?\b[Tt]ask goal\b[^.]*?\.', '', text)
        text = re.sub(r'[^.]*?\b(?:achieve|achieving)[:\s]+\*\*[^*]+\*\*[^.]*?\.', '', text)
        text = re.sub(r'which was achieved by', 'by', text)  # Fix orphaned clauses

        # Clean up markdown artifacts
        text = re.sub(r'\*\*', '', text)  # Remove bold markers

        # Fix spacing and punctuation
        text = re.sub(r'\.\.+', '.', text)
        text = re.sub(r'\.\s*\.\s*', '. ', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\s+([.,!?])', r'\1', text)  # Remove space before punctuation

        # Remove empty sentences
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        text = '. '.join(sentences)

        # Ensure proper sentence ending
        if text and not text.endswith(('.', '!', '?')):
            text += '.'

        # STRICT 2-3 sentence limit as requested
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if len(sentences) > 3:
            # Keep only first 3 sentences
            text = '. '.join(sentences[:3]) + '.'
        elif len(sentences) == 1:
            # If only 1 sentence, that's fine too
            text = sentences[0] + '.'
        else:
            text = '. '.join(sentences) + '.'

        return text.strip()
    
    def explain_action(self, step_number, action_details=None):
        question = f"What happened at that point?"
        if action_details:
            question += f" About: {action_details}"
        return self.generate_explanation(question)

    def explain_failure(self, step_number):
        question = "What went wrong?"
        return self.generate_explanation(question)

    def explain_sequence(self, start_step, end_step):
        question = "What happened during that time?"
        return self.generate_explanation(question)
