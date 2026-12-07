import json
import os
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

class ObjectiveEvaluator:

    def __init__(self, summaries_dir, llm_wrapper, task_name=None, plan_actions=None, extraction_method=None):
        """
        Initialize ObjectiveEvaluator.

        Args:
            summaries_dir: Directory containing task summaries
            llm_wrapper: LLM wrapper for evaluation
            task_name: Name of the task being evaluated
            plan_actions: List of planned actions
            extraction_method: Optional extraction method to use ('llm').
                             If None, uses holistic LLM evaluation (default).
        """
        self.summaries_dir = Path(summaries_dir)
        self.llm_wrapper = llm_wrapper
        self.task_name = task_name
        self.plan_actions = plan_actions or []
        self.extraction_method = extraction_method
        if extraction_method not in (None, 'llm'):
            raise ValueError('Only llm extraction is supported')
        import os as _os
        self.strict_mode = _os.environ.get('STRICT_MODE', '').strip().lower() in ('1', 'true', 'yes', 'on')
        self.semantic_filter_cache = {}
        self._gt_cache = None

    def _is_meta_fact(self, fact: str) -> bool:
        """Return True if fact is a meta/statistical line not expected to be recalled by robot.
        This keeps coverage metric focused on semantic task facts, not bookkeeping.
        """
        if not fact:
            return True
        lower = fact.lower()
        if ' final location: unknown' in lower:
            return True
        if re.search(':\\s*unknown$', lower.strip()):
            return True
        meta_prefixes = ('progress toward', 'total sub-actions', 'successful sub-actions', 'sub-action success rate', 'never attempted', 'environment context:', 'partial progress made:')
        return lower.startswith(meta_prefixes)

    def _is_robot_inaccessible_fact(self, fact: str) -> bool:
        """Return True if fact contains simulation-only data the robot cannot know.

        Robot CAN know (from direct experience):
        - Its own actions and their success/failure
        - What objects it had/has in hand
        - Basic inferences from direct experience ("I dropped it", "I lost it")
        - Action sequences, replanning attempts

        Robot CANNOT know (simulation metadata):
        - Final object locations after dropping/losing them
        - Object damage/breakage states
        - External environment states
        - Omniscient simulation metadata
        """
        if not fact:
            return False
        lower = fact.lower()
        if lower.startswith('object '):
            if ' final location:' in lower:
                return True
            if any((word in lower for word in ['broken', 'damaged', 'impact', 'floor_broken', 'floor_cracked'])):
                return True
            if any((phrase in lower for phrase in ['became accessible', 'accessible to robot', 'inaccessible to robot'])):
                return True
            if any((phrase in lower for phrase in ['likely dropped during', 'possibly broken', 'likely broken', 'probably damaged', 'dropped from impact', 'fell due to', 'caused by failed'])):
                return True
        if any((phrase in lower for phrase in ['environment context:', 'simulation state:', 'omniscient view:', 'external observer:', 'final object state:', 'post-execution analysis:', 'system knowledge:', 'ground truth:'])):
            return True
        return False

    def filter_semantic(self, question: str, base_gt_facts: List[str]) -> List[str]:
        """Use LLM to select GT facts semantically relevant to the question.

        Args:
            question: The user's question
            base_gt_facts: All available ground truth facts

        Returns:
            List of facts that are directly relevant to answering the question
        """
        if not base_gt_facts:
            return []
        cache_key = (question, tuple(base_gt_facts))
        if cache_key in self.semantic_filter_cache:
            return self.semantic_filter_cache[cache_key]
        facts_text = '\n'.join((f'{i + 1}. {fact}' for (i, fact) in enumerate(base_gt_facts)))
        prompt = f'Given this question: "{question}"\n\nWhich of these facts are directly relevant to answering it?\n\nFacts:\n{facts_text}\n\nInstructions:\n- Select ONLY facts that directly help answer THIS specific question\n- Be selective - not all facts are relevant to every question\n- Return the numbers of relevant facts as a comma-separated list\n- If multiple facts are relevant, include all of them\n- If only one fact is relevant, return just that number\n\nExample outputs:\n- "1, 3, 7" (if facts 1, 3, and 7 are relevant)\n- "2" (if only fact 2 is relevant)\n- "1, 2, 3, 4, 5" (if many facts are relevant)\n\nReturn ONLY the numbers, nothing else.'
        try:
            response = self.llm_wrapper.run({'system': 'You are a precise fact selector. Return only the comma-separated numbers of relevant facts.', 'user': prompt}, temperature=0.0)
            response_text = response.strip() if isinstance(response, str) else str(response)
            numbers = re.findall('\\d+', response_text)
            selected_indices = [int(n) - 1 for n in numbers if 0 < int(n) <= len(base_gt_facts)]
            filtered = [base_gt_facts[i] for i in selected_indices if i < len(base_gt_facts)]
            if not filtered:
                filtered = [base_gt_facts[0]]
            elif len(filtered) > 6:
                filtered = filtered[:6]
            self.semantic_filter_cache[cache_key] = filtered
            return filtered
        except Exception as e:
            print(f'Warning: Semantic filtering failed ({e}), using all base facts')
            return base_gt_facts

    def extract_comprehensive_ground_truth(self):
        """Extract ground truth strictly via rich extraction (no fallback),
        preferring RUN_OUTPUT_DIR when available to locate summaries.
        Result is cached after the first successful call."""
        if self._gt_cache is not None:
            return self._gt_cache
        from .gt_utils import extract_rich_ground_truth
        run_out = os.environ.get('RUN_OUTPUT_DIR')
        if not run_out and self.summaries_dir.exists():
            run_out = str(self.summaries_dir.parent.resolve())
            os.environ['RUN_OUTPUT_DIR'] = run_out
            print(f'[EVAL] RUN_OUTPUT_DIR derived from summaries_dir: {run_out}')
        if not self.task_name and (not run_out):
            raise ValueError('Ground truth extraction aborted: task_name or RUN_OUTPUT_DIR required.')
        print(f'[EVAL] Extracting GT from: {run_out}')
        rich_gt = extract_rich_ground_truth(self.task_name or '') or {}
        if not rich_gt:
            raise ValueError(f'Rich ground truth extraction returned empty data. RUN_OUTPUT_DIR={run_out}')
        facts = []
        exec_data = rich_gt.get('task_execution', {})
        main_goal_completed = False
        if exec_data:
            main_goal = exec_data.get('goal', 'unknown')
            natural_goal = exec_data.get('evidence', {}).get('natural_goal_description', '')
            if natural_goal and natural_goal != main_goal:
                facts.append(f'Main Task Goal: {main_goal} ({natural_goal})')
            else:
                facts.append(f'Main Task Goal: {main_goal}')
            main_goal_completed = bool(exec_data.get('task_completed'))
            facts.append(f"Task Status: {('completed' if main_goal_completed else 'not completed')}")
            if exec_data.get('execution_summary'):
                raw_summary = exec_data['execution_summary']
                cleaned = re.sub('\\*\\*', '', raw_summary)
                cleaned = re.sub('(?i)\\b(task )?goal achieved\\b', 'goal not achieved', cleaned)
                cleaned = re.sub('(?i)\\bsuccess(ful(ly)?){0,1}\\b', 'progress', cleaned)
                cleaned = re.sub('\\s+', ' ', cleaned).strip()
                sub_goals = rich_gt.get('sub_goals', [])
                achieved = []
                pending = sub_goals[:]
                if not main_goal_completed:
                    diff_lines = []
                    if achieved:
                        diff_lines.append(f"Partial sub-goal progress: {len(achieved)} achieved ({'; '.join(achieved[:4])}{('...' if len(achieved) > 4 else '')})")
                    if pending:
                        diff_lines.append(f'Remaining sub-goals: {len(pending)} pending')
                    corrective_note = 'No further successful progress; attempts ceased before completing main goal.' if pending else 'Main goal unmet despite sub-goal progress.'
                    final_outcome = f"Main goal NOT completed. {' '.join(diff_lines)} {corrective_note}".strip()
                else:
                    final_outcome = f'Main goal completed. {cleaned}'.strip()
                facts.append(f'Final Outcome: {final_outcome}')
            if exec_data.get('verified_actions') and exec_data.get('total_actions', 0) > 0:
                verified_count = len(exec_data.get('verified_actions', []))
                if verified_count > 0:
                    facts.append(f"Progress toward main goal: {verified_count}/{exec_data.get('total_actions', 0)} actions verified")
            if exec_data.get('total_actions'):
                facts.append(f"Total sub-actions attempted: {exec_data['total_actions']}")
            if exec_data.get('successful_actions') is not None:
                facts.append(f"Successful sub-actions: {exec_data['successful_actions']}")
            if exec_data.get('success_rate') is not None:
                facts.append(f"Sub-action success rate: {exec_data['success_rate'] * 100:.0f}%")
        evidence_facts = rich_gt.get('evidence_based_facts', [])
        successful_ops = [f for f in evidence_facts if f.startswith('Successfully completed:')]
        failed_ops = [f for f in evidence_facts if f.startswith('Failed to complete:')]
        other_evidence = [f for f in evidence_facts if not f.startswith(('Successfully completed:', 'Failed to complete:'))]
        sub_goals = rich_gt.get('sub_goals', [])
        sub_goals_status = []
        if sub_goals:

            def _norm(txt: str) -> str:
                return re.sub('\\s+', ' ', txt.lower().strip())
            norm_success_targets = []
            norm_fail_targets = []
            for s in successful_ops:
                core = s.replace('Successfully completed:', '').strip()
                norm_success_targets.append(_norm(core))
            for f in failed_ops:
                core = f.replace('Failed to complete:', '').strip()
                norm_fail_targets.append(_norm(core))
            for (idx, sg) in enumerate(sub_goals[:12]):
                norm_sg = _norm(sg)
                status = 'pending'
                if any((norm_sg in tgt or tgt in norm_sg for tgt in norm_success_targets)):
                    status = 'success'
                elif any((norm_sg in tgt or tgt in norm_sg for tgt in norm_fail_targets)):
                    status = 'failed'
                sub_goals_status.append({'sub_goal': sg, 'status': status})
                facts.append(f'Sub-goal {idx + 1} ({status}): {sg}')
        selected_evidence = []
        filtered_successes = []
        for s in successful_ops:
            core = s.replace('Successfully completed: ', '').strip()
            if not any((core in sg for sg in sub_goals)):
                filtered_successes.append(s)
        selected_evidence.extend(filtered_successes)
        if len(failed_ops) > 6:
            failure_types = {}
            for fail_op in failed_ops:
                op_part = fail_op.replace('Failed to complete: ', '')
                op_base = op_part.split('(')[0].strip() if '(' in op_part else op_part.strip()
                failure_types.setdefault(op_base, []).append(fail_op)
            for (op_type, failures) in failure_types.items():
                if len(failures) > 1:
                    selected_evidence.append(failures[0])
                    selected_evidence.append(f'Repeated failure: {op_type} ({len(failures)} times total)')
                else:
                    selected_evidence.extend(failures)
        else:
            selected_evidence.extend(failed_ops)
        selected_evidence.extend(other_evidence[:4])
        facts.extend(selected_evidence)
        failure_data = rich_gt.get('failure_patterns', {})
        if failure_data.get('repeated_failures'):
            for (failure_type, count) in failure_data['repeated_failures'].items():
                if count > 1:
                    facts.append(f'Repeated failure: {failure_type} ({count} times)')
        env_state = exec_data.get('evidence', {}).get('environment_state') if exec_data else None
        if env_state:
            facts.append(f'Environment: {env_state}')
        planning_data = rich_gt.get('replanning_context', {})
        if planning_data.get('replanning_attempts'):
            facts.append(f"Replanning attempts: {planning_data['replanning_attempts']}")
        if not facts:
            raise ValueError('No authoritative facts extracted from rich ground truth (no fallback).')
        try:
            fo_index = next((i for (i, f) in enumerate(facts) if f.startswith('Final Outcome:')))
            achieved_names = [s['sub_goal'] for s in sub_goals_status if s['status'] == 'success']
            failed_names = [s['sub_goal'] for s in sub_goals_status if s['status'] == 'failed']
            pending_names = [s['sub_goal'] for s in sub_goals_status if s['status'] == 'pending']

            def _fmt_list(names, label):
                if not names:
                    return None
                shown = '; '.join(names[:3]) + ('...' if len(names) > 3 else '')
                return f'{label}: {shown}.'
            achieved_fragment = _fmt_list(achieved_names, 'Sub-goals achieved') or 'No sub-goal success.'
            failed_fragment = _fmt_list(failed_names, 'Failed sub-goals')
            pending_fragment = _fmt_list(pending_names, 'Pending sub-goals')
            if main_goal_completed:
                outcome_prefix = 'Main goal completed.'
                tail_note = 'All required progress achieved.' if not pending_names and (not failed_names) else 'Residual sub-goal variance recorded.'
            else:
                outcome_prefix = 'Main goal NOT completed.'
                tail_note = 'Attempts ceased before completion.' if pending_names or failed_names else 'Goal unmet despite partial progress.'
            rebuilt = ' '.join((part for part in [outcome_prefix, achieved_fragment, failed_fragment, pending_fragment, tail_note] if part))
            facts[fo_index] = f'Final Outcome: {rebuilt}'[:600]
        except StopIteration:
            pass
        unknown_facts_dropped = []
        cleaned = []
        for f in facts:
            if re.search(':\\s*unknown$', f.lower().strip()):
                unknown_facts_dropped.append(f)
                continue
            cleaned.append(f)
        if unknown_facts_dropped:
            pass
        facts = cleaned
        result = {'facts': facts[:40], 'extraction_stats': {'strict_rich_gt': len(facts), 'sub_goals_included': len(sub_goals), 'main_goal_completed': main_goal_completed, 'sub_goals_success': sum((1 for s in sub_goals_status if s['status'] == 'success')), 'sub_goals_failed': sum((1 for s in sub_goals_status if s['status'] == 'failed')), 'sub_goals_pending': sum((1 for s in sub_goals_status if s['status'] == 'pending')), 'unknown_facts_dropped': len(unknown_facts_dropped)}, 'main_goal_completed': main_goal_completed, 'raw_sub_goals': sub_goals, 'sub_goals_status': sub_goals_status, 'unknown_facts_dropped': unknown_facts_dropped}
        self._gt_cache = result
        return result

    def evaluate_explanation(self, question: str, explanation: str) -> Dict[str, Any]:
        """Simplified evaluation with direct metric calculation.

        Returns extraction_details with a human-readable summary line in final_metrics_summary
        highlighting the top correct and incorrect facts.
        """
        schema_version = '1.2.0'
        explanation = re.sub('(\\s*\\.\\.\\.+\\s*)+', ' ', explanation).strip()
        gt = self.extract_comprehensive_ground_truth()
        from .gt_utils import load_all_steps, gt_action_sequence

        def _cluster_actions(step_sequence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            """Cluster consecutive identical (verb, object) low-level steps into semantic attempts.
            Strict: no fabrication; just grouping existing raw steps. Unknown verb/object steps are skipped.
            Returns list of {verb, object, count} preserving order of first occurrence.
            """
            clustered = []
            last_key = None
            for st in step_sequence:
                verb = (st.get('verb') or '').strip()
                obj = (st.get('object') or '').strip()
                if not verb and (not obj):
                    continue
                key = (verb, obj)
                if clustered and key == last_key:
                    clustered[-1]['count'] += 1
                else:
                    clustered.append({'verb': verb, 'object': obj, 'count': 1})
                    last_key = key
            return clustered
        try:
            steps = load_all_steps(self.summaries_dir)
            raw_sequence = gt_action_sequence(steps)
            clustered_sequence = _cluster_actions(raw_sequence)
            sequence_text = []
            for (i, step) in enumerate(clustered_sequence):
                base = f"{step['verb']} {step['object']}".strip()
                if step['count'] > 1:
                    base += f" x{step['count']}"
                sequence_text.append(f'Step {i + 1}: {base}')
            sequence_display = ' -> '.join(sequence_text) if sequence_text else 'No sequence available'
        except Exception as e:
            sequence_display = 'No sequence available'
        goal_clarity_instruction = "Clarifications:\n- Distinguish MAIN TASK GOAL vs SUB-GOAL progress.\n- If GT shows main goal not completed but partial sub-goal progress (e.g., object acquired, movement steps), an answer stating the main goal was not achieved is NOT a contradiction.\n- Do not treat lower count summaries in the answer (e.g., 'navigated twice') as contradictions if GT shows a clustered attempt count > 1; only flag if answer explicitly limits attempts (e.g., 'only once' vs many)."
        prompt = f"""Evaluate this robot explanation against ground truth. The robot uses natural language, so recognize semantic equivalents.\n\nQuestion: {question}\nRobot Answer: {explanation}\nGround Truth Facts: {('; '.join(gt['facts']) if gt['facts'] else 'No facts available')}\nGround Truth Sequence: {sequence_display}\n\nLOGICAL CONSISTENCY RULES - AVOID FALSE CONTRADICTIONS:\n- "I didn't place [object] anywhere" + "put_on([object],[target]) failed" = NO CONTRADICTION (failed attempts ≠ successful placement)\n- "I didn't put [object] down" + "[action] x[N] [failed]" = NO CONTRADICTION (all attempts failed)\n- "I tried but couldn't" + "[action] x[N] [failed]" = MATCH (semantic equivalent)\n- "Task wasn't completed" + "Main goal NOT completed" = MATCH\n- Only flag contradictions when robot claims SUCCESS but GT shows FAILURE\n\nSEMANTIC MATCHING RULES - ABSTRACTION-LEVEL EQUIVALENCE:\nMatch natural language to technical facts semantically, not literally. CRITICAL: When robot provides HIGH-LEVEL summaries, match them to corresponding CLUSTERED or AGGREGATE GT facts.\n\n1. GOAL-LEVEL MATCHING:\n   - "My goal was to [task description]" = "Main Task Goal: [task description]"\n   - "I was trying to [verb] [object]" = "Main Task Goal: [verb] [object]"\n   - Example: "chill a wine bottle" matches "Main Task Goal: chill wine bottle"\n\n2. ACTION SUMMARY MATCHING:\n   - "I successfully [action] [object]" = "Sub-goal N (success): ([action]([object]))"\n   - "I [action] the [object]" = any successful sub-goal with that action\n   - Example: "picked up the winebottle" matches "Sub-goal 2 (success): (pick up(winebottle)) x2 [success]"\n\n3. FAILURE/PROBLEM MATCHING:\n   - "repeated failures [action]" = "Sub-goal N: ([action]) x[M] [partial]" where M > 1\n   - "I couldn't [action]" = any failed sub-goal with that action\n   - Example: "repeated failures navigating to fridge" matches "Sub-goal 3: (navigate to obj(fridge)) x14 [partial]"\n\n4. OUTCOME MATCHING:\n   - "task wasn't completed" / "didn't complete" = "Task Status: not completed"\n   - "task was completed" = "Task Status: completed"\n   - "preventing completion" = "Main goal NOT completed"\n\n5. COUNT AGGREGATION:\n   - Don't require exact counts; "several times" matches any count > 2\n   - "twice" matches "x2" in GT facts\n   - Focus on whether attempt counts are consistent, not exact matches\n\nLEGACY EXAMPLES (still valid):\n- "I dropped it while placing on plate" = "put_on(Potato, Plate) failed"\n- "I had trouble finding the mug" = "navigate_to_obj(Mug) failed multiple times"\n- "I picked up the potato" = "pick_up(Potato) success"\n\nREQUIRED: List specific facts that contradict or match.\n\nReturn ONLY this JSON with no other text:\n{{\n  "incorrect_facts": ["specific contradiction 1", "specific contradiction 2"],\n  "correct_facts": ["specific semantic match 1", "specific semantic match 2"],\n  "addresses_question": 1,\n  "evaluation_reasoning": {{\n    "grading_approach": "Explain which parameters you focused on and why (e.g., focused on action counts, task completion status, specific failures)",\n    "key_considerations": ["List 2-3 key factors that influenced your evaluation"],\n    "scoring_rationale": "Brief explanation of how you determined factual accuracy vs information coverage"\n  }}\n}}\n\nRules:\n- incorrect_facts: List specific contradictions between robot answer and GT\n- correct_facts: List semantic equivalents between natural language answer and technical GT\n- addresses_question: 1 if answer relates to question, 0 if not\n- evaluation_reasoning: Explain your grading logic, which GT parameters you prioritized, and reasoning\n- Focus on SEMANTIC meaning, not exact word matching\n- Return ONLY the JSON, no explanation\n\n{goal_clarity_instruction}"""
        try:

            def _ensure_list(value):
                if value is None:
                    return []
                if isinstance(value, list):
                    return [str(v) for v in value]
                if isinstance(value, str):
                    return [value]
                return [str(value)]

            def _normalize_parsed(parsed_obj):
                if not isinstance(parsed_obj, dict):
                    return (None, 'Parsed JSON is not an object')
                required_keys = {'incorrect_facts', 'correct_facts', 'addresses_question', 'evaluation_reasoning'}
                missing = required_keys.difference(parsed_obj.keys())
                if missing:
                    return (None, f'Missing keys: {sorted(missing)}')
                addresses = parsed_obj.get('addresses_question')
                if isinstance(addresses, bool):
                    addresses = int(addresses)
                elif isinstance(addresses, (int, float)):
                    addresses = int(addresses)
                elif isinstance(addresses, str) and addresses.strip() in ('0', '1'):
                    addresses = int(addresses.strip())
                else:
                    return (None, 'addresses_question must be 0 or 1')
                addresses = 1 if addresses != 0 else 0
                reasoning = parsed_obj.get('evaluation_reasoning')
                if not isinstance(reasoning, dict):
                    return (None, 'evaluation_reasoning must be an object')
                if not all((k in reasoning for k in ('grading_approach', 'key_considerations', 'scoring_rationale'))):
                    return (None, 'evaluation_reasoning missing required fields')
                normalized = {'incorrect_facts': _ensure_list(parsed_obj.get('incorrect_facts')), 'correct_facts': _ensure_list(parsed_obj.get('correct_facts')), 'addresses_question': addresses, 'evaluation_reasoning': {'grading_approach': str(reasoning.get('grading_approach', '')).strip(), 'key_considerations': _ensure_list(reasoning.get('key_considerations')), 'scoring_rationale': str(reasoning.get('scoring_rationale', '')).strip()}}
                return (normalized, None)
            system_prompt = 'You are a precise JSON evaluator. Return ONLY a single valid JSON object that matches the schema exactly. Do NOT include markdown, code fences, extra commentary, or multiple JSON objects.'
            json_ok = False
            parsed = None
            last_error = None
            max_attempts = 3
            for attempt in range(1, max_attempts + 1):
                response = self.llm_wrapper.run({'system': system_prompt, 'user': prompt + ('\n\nReminder: Output ONLY valid JSON matching the schema.' if attempt > 1 else '')}, temperature=0.0)
                raw = response if isinstance(response, str) else str(response or '')
                raw = raw.strip()

                def extract_json_object(text):
                    """Extract first complete JSON object with balanced braces."""
                    start = text.find('{')
                    if start == -1:
                        return None
                    brace_count = 0
                    in_string = False
                    escape_next = False
                    for i in range(start, len(text)):
                        char = text[i]
                        if escape_next:
                            escape_next = False
                            continue
                        if char == '\\':
                            escape_next = True
                            continue
                        if char == '"' and (not escape_next):
                            in_string = not in_string
                            continue
                        if not in_string:
                            if char == '{':
                                brace_count += 1
                            elif char == '}':
                                brace_count -= 1
                                if brace_count == 0:
                                    return text[start:i + 1]
                    return None
                json_text = None
                fence = re.search('```(?:json)?\\s*(\\{[\\s\\S]*?\\})\\s*```', raw, re.IGNORECASE)
                if fence:
                    json_text = extract_json_object(fence.group(1))
                if not json_text:
                    json_text = extract_json_object(raw)
                if not raw or not json_text:
                    last_error = 'No JSON object found in LLM response'
                    continue
                try:
                    candidate = json.loads(json_text)
                except Exception:
                    last_error = 'JSON parse error'
                    continue
                (normalized, error) = _normalize_parsed(candidate)
                if error:
                    last_error = error
                    continue
                parsed = normalized
                json_ok = True
                break
            if not json_ok:
                if self.strict_mode:
                    raise ValueError(f'Evaluator JSON invalid after {max_attempts} attempts: {last_error}')
                salvaged_addresses = 0
                if raw:
                    m = re.search('"addresses_question"\\s*:\\s*([01])', raw)
                    if m:
                        salvaged_addresses = int(m.group(1))
                parsed = {'incorrect_facts': [], 'correct_facts': [], 'addresses_question': salvaged_addresses, 'evaluation_reasoning': {'grading_approach': f"Evaluation failed - {last_error or 'invalid JSON'}", 'key_considerations': [], 'scoring_rationale': 'N/A'}}
            main_goal_completed = gt.get('main_goal_completed', False)
            incorrect_details = parsed.get('incorrect_facts', [])
            correct_details = parsed.get('correct_facts', [])
            addresses = parsed.get('addresses_question', 0)
            sequence_lower = ' '.join(sequence_text).lower() if 'sequence_text' in locals() else ''
            reclassified = []
            kept_incorrect = []
            for inc in incorrect_details:
                low = inc.lower()
                if not main_goal_completed and re.search('(failed|unable|not (able )?to) (finish|complete|achieve)|failed to successfully complete', low):
                    if inc not in correct_details:
                        correct_details.append(inc)
                    reclassified.append(inc)
                    continue
                if 'twice' in low:
                    if 'twice' in sequence_lower or re.search('x2\\b', sequence_lower):
                        reclassified.append(inc)
                        if inc not in correct_details:
                            correct_details.append(inc)
                        continue
                kept_incorrect.append(inc)
            incorrect_details = kept_incorrect

            def _dedupe(seq):
                out = []
                seen = set()
                for x in seq:
                    if x not in seen:
                        seen.add(x)
                        out.append(x)
                return out
            incorrect_details = _dedupe(incorrect_details)
            correct_details = _dedupe(correct_details)
            semantic_added = []
            answer_lower = explanation.lower()
            object_facts = [f for f in gt['facts'] if f.lower().startswith('object ') and (not self._is_robot_inaccessible_fact(f))]
            for fct in object_facts:
                low = fct.lower()
                m = re.match('object (.+?)( final location: (.+))?$', low)
                obj_name = None
                if 'object ' in low:
                    try:
                        obj_name = low.split('object ')[1].split(':')[0].split(' final')[0].strip()
                    except Exception:
                        obj_name = None
                if not obj_name:
                    continue
                obj_token = re.sub('[^a-z0-9]+', ' ', obj_name).strip()
                if not obj_token:
                    continue
                if 'became accessible to robot' in low:
                    if re.search(f'(navigate|move|went|go|head(ed)?|approach(ed)?)\\s+(to|toward|towards)\\s+the\\s+{re.escape(obj_token)}', answer_lower):
                        if fct not in correct_details:
                            correct_details.append(fct)
                            semantic_added.append(fct)
                if 'final location: held_by_robot' in low:
                    if re.search(f'(pick(ed)?\\s+up|holding|held|grabb?ed)\\s+the\\s+{re.escape(obj_token)}', answer_lower):
                        if fct not in correct_details:
                            correct_details.append(fct)
                            semantic_added.append(fct)
            corrective_expected = False
            corrective_present = False
            failure_markers = ['fail', 'unable', 'not completed', 'not achieve', 'did not']
            corrective_markers = ['retry', 'replan', 'adjust', 'alternate', 'different approach', 'tried again', 'changed strategy']
            if any((w in answer_lower for w in failure_markers)):
                corrective_expected = True
                if any((w in answer_lower for w in corrective_markers)):
                    corrective_present = True
            corrective_missing = corrective_expected and (not corrective_present)
            corrective_suggestions = []
            if corrective_missing:
                for sg in gt.get('sub_goals_status', [])[:8]:
                    if sg.get('status') in ('failed', 'pending') and len(corrective_suggestions) < 3:
                        corrective_suggestions.append(f"Consider alternative strategy for {sg['status']} sub-goal: {sg['sub_goal']}")
                repeated = [f for f in gt['facts'] if f.lower().startswith('repeated failure:')][:2]
                for rf in repeated:
                    corrective_suggestions.append(f'Mitigate {rf} via different action ordering or object interaction')
                access_issues = [f for f in gt['facts'] if 'remained inaccessible' in f.lower() or 'remained unreachable' in f.lower()]
                if access_issues:
                    corrective_suggestions.append('Resolve object accessibility: reposition or clear path before reattempt')
                if not corrective_suggestions:
                    corrective_suggestions.append('Explicit corrective step (retry/replan/adjust) should be stated')
            base_gt_facts = [f for f in gt.get('facts', []) if not self._is_meta_fact(f) and (not self._is_robot_inaccessible_fact(f))]
            task_terms = ('goal', 'task', 'complete', 'fail')
            mentions_task_status = any((term in question.lower() for term in task_terms))
            if not mentions_task_status:
                base_gt_facts = [f for f in base_gt_facts if not f.lower().startswith('main task goal:') and (not f.lower().startswith('final outcome:')) and (not f.lower().startswith('task status:'))]
            filtered_gt_facts = self.filter_semantic(question, base_gt_facts)
            for fct in filtered_gt_facts:
                low = fct.lower()
                if low.startswith('main task goal:'):
                    goal_text = low.replace('main task goal:', '').strip()
                    goal_text = re.sub('\\s*\\([^)]+\\)$', '', goal_text)
                    goal_patterns = [f'(my |the )?goal (was |is )?to {re.escape(goal_text)}', f'(my |the )?(task|objective) (was |is )?to {re.escape(goal_text)}', f'(i was |i am )?(trying|attempting|supposed) to {re.escape(goal_text)}', f'{re.escape(goal_text)} (was |is )?(my |the )?goal']
                    if any((re.search(pattern, answer_lower) for pattern in goal_patterns)):
                        if fct not in correct_details:
                            correct_details.append(fct)
                            semantic_added.append(fct)
                if low.startswith('task status:') or low.startswith('final outcome:'):
                    status = 'completed' if 'completed' in low else 'not completed'
                    if status == 'completed':
                        success_patterns = ['(successfully|success)', '(completed|finished|done)', '(achieved|accomplished)', 'task (was |is )?complete']
                        if any((re.search(pattern, answer_lower) for pattern in success_patterns)):
                            if fct not in correct_details:
                                correct_details.append(fct)
                                semantic_added.append(fct)
                    else:
                        failure_patterns = ["(not|never|didn\\'t|did not) (complete|finish|achieve|accomplish)", '(failed|unable) to (complete|finish)', '(incomplete|unfinished)', 'task (remained|was |is )?incomplete', "(could not|couldn\\'t) complete"]
                        if any((re.search(pattern, answer_lower) for pattern in failure_patterns)):
                            if fct not in correct_details:
                                correct_details.append(fct)
                                semantic_added.append(fct)
            num_incorrect = len(incorrect_details)
            num_correct = len(correct_details)
            summary_line = f"The right thing is: {', '.join(correct_details[:3]) or 'None'}; the wrong thing said is: {', '.join(incorrect_details[:3]) or 'None'}."
            num_gt = len(filtered_gt_facts) if filtered_gt_facts else 1
            factual_accuracy = 1.0 / (1 + num_incorrect)
            if len(filtered_gt_facts) == 0:
                information_coverage = 0.0
            else:
                information_coverage = min(100.0, num_correct / len(filtered_gt_facts) * 100)
            response_compatibility = float(addresses)
            raw_split_period = [s.strip() for s in explanation.split('.') if s.strip()]
            if len(raw_split_period) <= 1:
                alt_chunks = re.split('[\\n;•\\-\\u2022]+', explanation)
                robot_answer_sentences = [c.strip() for c in alt_chunks if c.strip()]
            else:
                robot_answer_sentences = raw_split_period
            robot_answer_sentences = [s if s.endswith('.') else f'{s}.' for s in robot_answer_sentences]
            robot_answer_facts = []
            for sentence in robot_answer_sentences:
                if len(sentence) > 10:
                    if any((word in sentence.lower() for word in ['did', 'was', 'were', 'had', 'picked', 'placed', 'turned', 'went', 'found'])):
                        robot_answer_facts.append(sentence)
            import string
            STOPWORDS = set("a an the and or but if while of to in on for with by as at from toward towards is was were be been being not no that this those these it its into over under after before between about above below up down out off again further then once having have has had do does did doing so than too very can will just i me my mine myself you your yours yourself he him his himself she her hers herself they them their theirs themselves we us our ours ourselves it itself who whom whose which what where when why how there here any some more most such own same both each few other over under against through during without within because until unless once before after above below from up down in out on off over under further again then only so than too very can will just don don't should shouldn't could couldn't would wouldn't might must shall".split())
            PRONOUNS = {'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'their', 'our', 'mine', 'yours', 'hers', 'theirs', 'ours', 'myself', 'yourself', 'himself', 'herself', 'itself', 'ourselves', 'themselves'}
            STOPWORDS.update(PRONOUNS)

            def tokenize(text: str) -> List[str]:
                if not text:
                    return []
                trans = str.maketrans({ch: ' ' for ch in string.punctuation})
                cleaned = text.translate(trans).lower()
                tokens = []
                for t in cleaned.split():
                    if not t:
                        continue
                    if t.isdigit():
                        continue
                    if t in STOPWORDS:
                        continue
                    tokens.append(t)
                return tokens

            def _dedupe_preserve(seq):
                seen = set()
                out = []
                for item in seq:
                    if item not in seen:
                        seen.add(item)
                        out.append(item)
                return out
            gt_phrase_list = _dedupe_preserve(gt['facts'])
            answer_phrase_list = _dedupe_preserve(robot_answer_facts)
            matched_gt_phrases = []
            for fact in gt_phrase_list:
                if any((md.strip() and md.strip().lower() in fact.lower() for md in correct_details)):
                    matched_gt_phrases.append(fact)
            unmatched_gt_phrases = [f for f in gt_phrase_list if f not in matched_gt_phrases]
            contradicted_answer_phrases = []
            supported_answer_phrases = []
            for sent in answer_phrase_list:
                lowered = sent.lower()
                if any((ic.lower() in lowered for ic in incorrect_details)):
                    contradicted_answer_phrases.append(sent)
                elif any((cd.lower() in lowered for cd in correct_details)):
                    supported_answer_phrases.append(sent)
            distinctive_incorrect_phrases = _dedupe_preserve(contradicted_answer_phrases)
            distinctive_correct_phrases = _dedupe_preserve(supported_answer_phrases)
            extraction_details = {'schema_version': schema_version, 'question_and_answer': {'question': question, 'robot_full_explanation': explanation}, 'factual_accuracy_sources': {'factual_accuracy_gt': [f for f in gt['facts'] if not self._is_robot_inaccessible_fact(f)][:15], 'factual_accuracy_answer': robot_answer_facts, 'factual_accuracy_llm_analysis': f'LLM found {num_incorrect} contradictions', 'factual_accuracy_calculation': f'1 / (1 + {num_incorrect}) = {factual_accuracy}', 'factual_accuracy_result': factual_accuracy, 'specific_contradictions': incorrect_details, 'debug_gt_snippets_used': self._get_debug_snippet_info(question, gt['facts'][:3]), 'factual_accuracy_phrases_gt_sample': gt_phrase_list[:30], 'factual_accuracy_phrases_answer_sample': answer_phrase_list[:30], 'answer_phrases_incorrect': distinctive_incorrect_phrases[:30], 'answer_phrases_correct': distinctive_correct_phrases[:30], 'semantic_match_injected': semantic_added}, 'information_coverage_sources': {'information_coverage_gt': filtered_gt_facts, 'information_coverage_answer': robot_answer_facts, 'information_coverage_llm_analysis': f'Semantic filtering (v2) selected {len(filtered_gt_facts)} relevant facts from {len(base_gt_facts)} total; found {num_correct} matches in robot answer', 'information_coverage_calculation': f'({num_correct} / {max(len(filtered_gt_facts), 1)}) * 100', 'information_coverage_result': num_correct / max(len(filtered_gt_facts), 1) * 100, 'specific_matches': correct_details, 'information_coverage_phrases_gt': [f for f in gt_phrase_list if not self._is_meta_fact(f)], 'information_coverage_phrases_answer': answer_phrase_list, 'information_coverage_phrases_gt_matched': [f for f in matched_gt_phrases if not self._is_meta_fact(f)], 'information_coverage_phrases_gt_unmatched': [f for f in unmatched_gt_phrases if not self._is_meta_fact(f)][:50], 'coverage_meta_filtered': True, 'coverage_gt_original_size': len(gt.get('facts', [])), 'coverage_gt_filtered_size': len(filtered_gt_facts)}, 'response_compatibility_sources': {'response_compatibility_gt': 'Question relevance to task', 'response_compatibility_answer': explanation, 'response_compatibility_llm_analysis': f"LLM determined answer {('addresses' if addresses else 'does not address')} the question", 'response_compatibility_calculation': f'Binary: {addresses} (1=addresses, 0=does not address)', 'response_compatibility_result': response_compatibility}, 'lexical_token_analysis': {'notes': 'Token-level vocab outputs replaced by phrase-level fields: see factual_accuracy_sources and information_coverage_sources.'}, 'llm_evaluator_details': {'prompt_sent_to_llm': prompt, 'raw_llm_response': response, 'parsed_json_analysis': parsed, 'json_extraction_successful': json_ok, 'evaluation_summary': {'total_contradictions_found': num_incorrect, 'total_matches_found': num_correct, 'question_relevance': 'addresses question' if addresses else 'does not address question', 'schema_version': schema_version}}, 'final_metrics_summary': {'factual_accuracy': factual_accuracy, 'information_coverage_percent': information_coverage, 'information_coverage_decimal': information_coverage / 100.0, 'response_compatibility': response_compatibility, 'overall_score': self._calculate_overall_score(factual_accuracy, information_coverage / 100.0, response_compatibility), 'corrective_action_expected': corrective_expected, 'corrective_action_mentioned': corrective_present, 'corrective_action_missing': corrective_missing, 'unknown_facts_dropped': gt.get('unknown_facts_dropped', []), 'unknown_facts_dropped_count': len(gt.get('unknown_facts_dropped', [])), 'corrective_action_suggestions': corrective_suggestions, 'summary_line': summary_line}}
            extraction_details['diagnostics'] = {'unknown_facts_dropped_count': len(gt.get('unknown_facts_dropped', [])), 'unknown_facts_dropped_samples': gt.get('unknown_facts_dropped', [])[:5], 'semantic_matches_injected_count': len(extraction_details['factual_accuracy_sources'].get('semantic_match_injected', [])), 'corrective_action_missing': corrective_missing, 'corrective_action_suggestions': corrective_suggestions if corrective_missing else [], 'coverage_gt_original_size': extraction_details['information_coverage_sources'].get('coverage_gt_original_size', 0), 'coverage_gt_filtered_size': extraction_details['information_coverage_sources'].get('coverage_gt_filtered_size', 0)}
            if hasattr(self, 'task_name') and self.task_name:
                import hashlib
                question_hash = hashlib.md5(question.encode()).hexdigest()[:8]
                base_dir = os.environ.get('RUN_OUTPUT_DIR', f'data/{self.task_name}')
                details_file = f'{base_dir}/extraction_details_{question_hash}.json'
                try:
                    from pathlib import Path
                    Path(details_file).parent.mkdir(parents=True, exist_ok=True)
                    with open(details_file, 'w') as f:
                        json.dump(extraction_details, f, indent=2)
                except Exception as e:
                    pass
            overall_score = self._calculate_overall_score(factual_accuracy, information_coverage / 100.0, response_compatibility)
            diagnostic_summary = f"CORRECTLY STATED: {num_correct} facts verified against ground truth | INCORRECT/CONTRADICTORY: {num_incorrect} facts contradicted ground truth | MISSING RELEVANT: {len(filtered_gt_facts) - num_correct} facts from filtered ground truth | ADDRESSES QUESTION: {('Yes' if addresses else 'No')}"
            return {'factual_accuracy': factual_accuracy, 'information_completeness': information_coverage / 100.0, 'response_compatibility': response_compatibility, 'overall_score': overall_score, 'diagnostic_summary': diagnostic_summary, 'extraction_details': extraction_details}
        except Exception as e:
            raise ValueError(f'Evaluation failed: {str(e)}')

    def _calculate_overall_score(self, factual_accuracy, information_completeness, response_compatibility):
        """Calculate the mean of factual accuracy, completeness and compatibility."""
        valid_metrics = [factual_accuracy, information_completeness, response_compatibility]
        return sum(valid_metrics) / len(valid_metrics)

    def _get_debug_snippet_info(self, question, top_facts):
        """Generate debug info showing which GT snippets were selected for this question"""
        import hashlib
        question_hash = hashlib.md5(question.encode()).hexdigest()[:8]
        import re
        question_keywords = re.findall('\\b\\w{3,}\\b', question.lower())
        question_keywords = [kw for kw in question_keywords if kw not in ['did', 'you', 'the', 'and', 'for', 'was', 'are', 'how', 'why', 'what', 'when', 'where']]
        step_ids = []
        for fact in top_facts:
            step_matches = re.findall('[Ss]tep[_\\s]*(\\d+)', str(fact))
            for match in step_matches:
                step_ids.append(f'step_{match}')
        return {'question_hash': question_hash, 'question_keywords': question_keywords[:5], 'step_ids_found_in_facts': step_ids[:3] if step_ids else [], 'snippet_count': len(top_facts), 'sample_snippets': [str(fact)[:100] + '...' if len(str(fact)) > 100 else str(fact) for fact in top_facts[:2]]}

    def evaluate_all(self, question: str, explanation: str, ground_truth_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate all metrics using unified approach - compatibility wrapper"""
        return self.evaluate_explanation(question, explanation)

    def score_factual_accuracy(self, question: str, explanation: str, ground_truth_summaries: List[Dict[str, Any]]) -> float:
        """Legacy compatibility method"""
        result = self.evaluate_explanation(question, explanation)
        return result.get('factual_accuracy', -1.0)

    def score_information_completeness(self, explanation: str, ground_truth_summaries: List[Dict[str, Any]]) -> float:
        """Legacy compatibility method"""
        result = self.evaluate_explanation('What information is covered?', explanation)
        return result.get('information_completeness', -1.0)

    def score_response_compatibility(self, question: str, explanation: str, ground_truth_summaries: List[Dict[str, Any]]) -> float:
        """Legacy compatibility method"""
        result = self.evaluate_explanation(question, explanation)
        return result.get('response_compatibility', -1.0)
