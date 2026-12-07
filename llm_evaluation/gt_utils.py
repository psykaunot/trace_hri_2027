from pathlib import Path
import os
import json
import re
from typing import Dict, List, Any

def load_all_steps(summaries_dir):
    return [json.loads(p.read_text()) for p in sorted(Path(summaries_dir).glob("step_*_flat_summary.json"), key=lambda p: int(p.stem.split("_")[1]))]

def minimal_snippets_for_question(steps, k=4):
    return "\n".join(json.dumps({"step":s.get("step"), "action_context":s["flat_summary"]["raw_data"].get("action_context", {})}) for s in steps[:k])

def gt_action_sequence(steps):
    sequence=[]
    for s in steps:
        action=str(s["flat_summary"]["raw_data"].get("action_context",{}).get("action_attempted", ""))
        match=re.search(r"\(?([a-z_]+)\(([^)]*)\)",action)
        sequence.append({"verb":match.group(1) if match else action.lower(), "object":match.group(2).lower() if match else "", "location":""})
    return sequence

def gt_factor_vocab(steps):
    factors=set()
    for s in steps:
        for f in s["flat_summary"]["raw_data"].get("decision_factors",[]):
            clean=re.sub(r"[^\w\s]","",str(f).lower()).strip()
            if clean and len(clean.split())<=3: factors.add(clean)
    return sorted(factors or {"error_handling","planning"})[:25]

def _extract_original_plan(task_dir) -> list:
    """Extract original planned actions from plans.txt"""
    plans_file = task_dir / 'plans.txt'
    if not plans_file.exists():
        return []
    try:
        with open(plans_file, 'r') as f:
            content = f.read()
        lines = content.split('\n')
        original_plan = []
        for line in lines:
            line = line.strip()
            if '°°°°°°°°°°°°°°°°°°°' in line or 'New plan:' in line:
                if original_plan:
                    break
            elif line.startswith('(') and ')' in line and ('New plan:' not in line):
                original_plan.append(line)
        return original_plan[:14]
    except Exception:
        return []

def _extract_object_states(verified_actions: list) -> Dict[str, Dict[str, Any]]:
    """Extract object state changes from verified actions sequence"""
    import re
    object_states = {}
    for action_data in verified_actions:
        action = action_data.get('action', '')
        success = action_data.get('success', False)
        step = action_data.get('step', 0)
        if '(' not in action:
            continue
        action_match = re.match('\\(([^(]+)\\(([^)]*)\\)\\)', action)
        if not action_match:
            continue
        action_type = action_match.group(1).strip()
        params = action_match.group(2).strip()
        if not params:
            continue
        param_parts = [p.strip() for p in params.split(',')]
        obj_name = param_parts[0] if param_parts else 'unknown'
        if obj_name == 'unknown' or not obj_name:
            continue
        if obj_name not in object_states:
            object_states[obj_name] = {'location_changes': [], 'condition_changes': [], 'final_location': 'unknown', 'interactions': []}
        obj_state = object_states[obj_name]
        obj_state['interactions'].append(f"Step {step}: {action} ({('success' if success else 'failed')})")
        if success:
            if 'navigate_to_obj' in action_type:
                obj_state['condition_changes'].append('became accessible to robot')
            elif 'pick_up' in action_type:
                obj_state['location_changes'].append(f'Step {step}: picked up by robot')
                obj_state['final_location'] = 'held_by_robot'
            elif 'put_on' in action_type and len(param_parts) > 1:
                target = param_parts[1].strip()
                obj_state['location_changes'].append(f'Step {step}: placed on {target}')
                obj_state['final_location'] = target
                obj_state['condition_changes'].append('released from robot grip after successful placement')
            elif 'put_in' in action_type and len(param_parts) > 1:
                target = param_parts[1].strip()
                obj_state['location_changes'].append(f'Step {step}: placed in {target}')
                obj_state['final_location'] = target
                obj_state['condition_changes'].append('released from robot grip after successful placement')
        elif ('put_on' in action_type or 'put_in' in action_type) and obj_state['final_location'] == 'held_by_robot':
            obj_state['condition_changes'].append('likely dropped during failed placement attempt')
            obj_state['condition_changes'].append('possibly broken from impact')
            obj_state['final_location'] = 'floor_broken'
            obj_state['location_changes'].append(f'Step {step}: dropped during failed placement')
        elif 'pick_up' in action_type:
            obj_state['condition_changes'].append('remained inaccessible or stuck')
        elif 'navigate_to_obj' in action_type:
            obj_state['condition_changes'].append('remained unreachable by robot')
    return object_states

def extract_rich_ground_truth(task_name: str) -> Dict[str, Any]:
    """
    Extract comprehensive ground truth from multiple sources:
    1. Final flat execution record
    2. plans.txt (failure patterns and replanning)  
    3. Recorded execution evidence
    """
    import json
    from pathlib import Path
    run_out = os.environ.get('RUN_OUTPUT_DIR') if 'os' in globals() else None
    if run_out:
        task_dir = Path(run_out)
    else:
        task_dir = Path(f'data/{task_name}')
    if not task_dir.exists():
        return {}
    rich_gt = {'task_execution': {}, 'failure_patterns': {}, 'success_indicators': {}, 'replanning_context': {}, 'evidence_based_facts': [], 'sub_goals': []}
    summaries_dir = task_dir / 'flat_summaries'
    if summaries_dir.exists():
        step_files = list(summaries_dir.glob('step_*_flat_summary.json'))
        if step_files:

            def get_step_number(filepath):
                try:
                    return int(filepath.stem.split('_')[1])
                except (IndexError, ValueError):
                    return 0
            step_files = sorted(step_files, key=get_step_number)
            try:
                final_step_file = step_files[-1]
                with open(final_step_file, 'r') as f:
                    final_summary = json.load(f)
                summary_type = final_summary.get('summary_type', 'flat')
                flat_data = final_summary.get('flat_summary', {}).get('raw_data', {})
                if flat_data:
                    verified_actions = flat_data.get('verified_actions', [])
                    total_actions = len(verified_actions)
                    successful_actions = sum((1 for a in verified_actions if a.get('success')))
                    success_rate = successful_actions / total_actions if total_actions > 0 else 0
                    successful_ops = [a.get('action', str(a)) for a in verified_actions if a.get('success')]
                    failed_ops = [a.get('action', str(a)) for a in verified_actions if not a.get('success')]
                    llm_summary = final_summary.get('flat_summary', {}).get('llm_summary', '')
                    task_completed = flat_data.get('task_completed')
                    if task_completed is None:
                        task_completed = success_rate > 0.8
                    rich_gt['task_execution'] = {'goal': flat_data.get('task_goal', ''), 'task_completed': task_completed, 'total_actions': total_actions, 'successful_actions': successful_actions, 'success_rate': success_rate, 'verified_actions': verified_actions, 'execution_summary': llm_summary, 'evidence': {'successful_operations': successful_ops, 'failed_operations': failed_ops}}
                    execution_data = {'goal_description': flat_data.get('task_goal', ''), 'task_completed': task_completed, 'execution_analysis': {'total_verified_actions': total_actions, 'successful_actions': successful_actions, 'action_success_rate': success_rate}, 'verified_actions_performed': verified_actions, 'execution_summary': llm_summary, 'actual_evidence': {'successful_operations': successful_ops, 'failed_operations': failed_ops}}
                else:
                    execution_data = {}
                if execution_data:
                    actual_evidence = execution_data.get('actual_evidence', {})
                    successful_ops = actual_evidence.get('successful_operations', [])
                    failed_ops = actual_evidence.get('failed_operations', [])
                    filtered_success = [op for op in successful_ops if op and str(op).strip().lower() != 'unknown']
                    rich_gt['evidence_based_facts'].extend([f'Successfully completed: {op}' for op in filtered_success])
                    object_states = _extract_object_states(execution_data.get('verified_actions_performed', []))
                    if object_states:
                        rich_gt['object_states'] = object_states
                        state_facts = []
                        for (obj, state_info) in object_states.items():
                            if state_info.get('final_location'):
                                state_facts.append(f"Object {obj} final location: {state_info['final_location']}")
                            if state_info.get('condition_changes'):
                                for change in state_info['condition_changes']:
                                    state_facts.append(f'Object {obj}: {change}')
                        rich_gt['evidence_based_facts'] = state_facts + rich_gt['evidence_based_facts']
                    filtered_failed = [op for op in failed_ops if op and str(op).strip().lower() != 'unknown']
                    rich_gt['evidence_based_facts'].extend([f'Failed to complete: {op}' for op in filtered_failed])
                    attempted_actions = set([action.get('action', '') for action in execution_data.get('verified_actions_performed', [])])
                    original_plan = _extract_original_plan(task_dir)

                    def _compress_pairs(seq):
                        out = []
                        last = None
                        count = 0
                        for a in seq:
                            if a == last:
                                count += 1
                            else:
                                if last is not None:
                                    out.append((last, count))
                                last = a
                                count = 1
                        if last is not None:
                            out.append((last, count))
                        return out
                    success_set = set(filtered_success)
                    failed_set = set(filtered_failed)

                    def _annotate(pairs):
                        annotated = []
                        for (base, cnt) in pairs:
                            is_success = any((base in s for s in success_set))
                            is_failed = any((base in f for f in failed_set))
                            if is_success and is_failed:
                                status = 'partial'
                            elif is_success:
                                status = 'success'
                            elif is_failed:
                                status = 'failed'
                            elif base in attempted_actions:
                                status = 'attempted'
                            else:
                                status = 'planned'
                            count_part = f' x{cnt}' if cnt > 1 else ''
                            annotated.append(f'{base}{count_part} [{status}]')
                        return annotated
                    if original_plan:
                        comp = _compress_pairs(original_plan)
                        annotated = _annotate(comp)
                        rich_gt['sub_goals'] = [a for a in annotated if not a.lower().startswith('unknown')]
                        missed_actions = [action for action in original_plan if action not in attempted_actions]
                        if missed_actions:
                            rich_gt['evidence_based_facts'].extend([f'Never attempted (from original plan): {action}' for action in missed_actions[:5] if action and action.lower() != 'unknown'])
                    else:
                        verified = [a.get('action', '') for a in execution_data.get('verified_actions_performed', []) if a.get('action')]
                        if verified:
                            comp_v = _compress_pairs(verified)
                            annotated_v = _annotate(comp_v)
                            rich_gt['sub_goals'] = [a for a in annotated_v if not a.lower().startswith('unknown')]
                    try:
                        import re
                        success_objects = set()
                        for sop in filtered_success:
                            for m in re.findall('\\(([^()]+)\\)', sop):
                                for part in [p.strip() for p in m.split(',') if p.strip()]:
                                    if part and part[0].isupper():
                                        success_objects.add(part)
                        if success_objects:
                            rich_gt['evidence_based_facts'] = [f for f in rich_gt['evidence_based_facts'] if not ('remained unreachable by robot' in f and any((o in f for o in success_objects)))]
                    except Exception:
                        pass
                    if 'environment_state' in actual_evidence:
                        env_state = actual_evidence['environment_state']
                        if isinstance(env_state, str) and env_state.strip():
                            rich_gt['evidence_based_facts'].append(f'Environment context: {env_state}')
                    if 'partial_progress' in actual_evidence:
                        progress = actual_evidence['partial_progress']
                        if progress:
                            prog_str = str(progress).strip()
                            if prog_str and prog_str.lower() != 'unknown':
                                rich_gt['evidence_based_facts'].append(f'Partial progress made: {prog_str}')
                    if 'key_observations' in actual_evidence:
                        observations = actual_evidence['key_observations']
                        if isinstance(observations, list):
                            for obs in observations[:3]:
                                if obs and isinstance(obs, str):
                                    if obs.strip().lower() != 'unknown':
                                        rich_gt['evidence_based_facts'].append(f'Key observation: {obs}')
                        elif isinstance(observations, str) and observations.strip():
                            if observations.strip().lower() != 'unknown':
                                rich_gt['evidence_based_facts'].append(f'Key observation: {observations}')
            except Exception as e:
                print(f'[INFO] Could not extract task data: {e}')
    plans_file = task_dir / 'plans.txt'
    if plans_file.exists():
        try:
            with open(plans_file, 'r') as f:
                plans_content = f.read()
            failures = []
            lines = plans_content.split('\n')
            i = 0
            while i < len(lines):
                line = lines[i].strip()
                if line.startswith('#### Failure action:'):
                    failure_action = line.split('####')[1].strip()
                    if i + 1 < len(lines):
                        failure_reason = lines[i + 1].strip()
                        failures.append({'action': failure_action, 'reason': failure_reason})
                i += 1
            max_replan_reached = 'Maximum replanning attempts reached!' in plans_content
            replan_count = plans_content.count('New plan:')
            rich_gt['failure_patterns'] = {'failures': failures, 'total_failures': len(failures), 'max_replanning_reached': max_replan_reached, 'replanning_attempts': replan_count}
            if len(failures) > 1:
                stuck_pattern = []
                prev_failure = None
                for failure in failures:
                    if prev_failure and failure['action'] == prev_failure['action']:
                        stuck_pattern.append(failure['action'])
                    prev_failure = failure
                if stuck_pattern:
                    rich_gt['failure_patterns']['stuck_in_loop'] = True
                    rich_gt['failure_patterns']['loop_pattern'] = stuck_pattern
                    rich_gt['evidence_based_facts'].append('Robot got stuck in repetitive failure loop')
                    rich_gt['evidence_based_facts'].append(f"Loop pattern: {' -> '.join(stuck_pattern[:3])}")
        except Exception as e:
            print(f'[INFO] Could not extract plans data: {e}')
    if rich_gt.get('task_execution', {}).get('task_completed') is False:
        rich_gt['success_indicators'] = {'task_completed': False, 'completion_evidence': 'No evidence of task completion in verified actions', 'reasons_for_failure': []}
        if rich_gt.get('failure_patterns', {}).get('max_replanning_reached'):
            rich_gt['success_indicators']['reasons_for_failure'].append('Maximum replanning attempts exceeded')
        if rich_gt.get('failure_patterns', {}).get('stuck_in_loop'):
            rich_gt['success_indicators']['reasons_for_failure'].append('Robot stuck in repetitive action loop')
        failures = rich_gt.get('failure_patterns', {}).get('failures', [])
        if failures:
            failure_reasons = [f['reason'] for f in failures]
            most_common_reason = max(set(failure_reasons), key=failure_reasons.count)
            rich_gt['success_indicators']['primary_failure_cause'] = most_common_reason
            rich_gt['evidence_based_facts'].append(f'Primary failure cause: {most_common_reason}')
    return rich_gt

def rich_snippets_for_question(task_name: str, question: str, k: int=5) -> str:
    """
    Generate filtered and sorted ground truth snippets based on question keywords.
    Reduced k from 10 to 5 and adds deduplication of contradictory facts.
    """
    import re
    question_lower = question.lower()
    question_keywords = re.findall('\\b\\w{3,}\\b', question_lower)
    question_keywords = [kw for kw in question_keywords if kw not in ['did', 'you', 'the', 'and', 'for', 'was', 'are', 'how', 'why', 'what', 'when', 'where']]
    rich_gt = extract_rich_ground_truth(task_name)
    if not rich_gt:
        return 'No ground truth data available'
    all_snippets = []
    if rich_gt.get('task_execution'):
        exec_data = rich_gt['task_execution']
        all_snippets.append({'text': f"Goal: {exec_data.get('goal', 'unknown')}", 'priority': 1, 'step': 0})
        all_snippets.append({'text': f"Completed: {exec_data.get('task_completed', False)}", 'priority': 1, 'step': 0})
        all_snippets.append({'text': f"Actions: {exec_data.get('successful_actions', 0)}/{exec_data.get('total_actions', 0)} successful", 'priority': 2, 'step': 0})
        if exec_data.get('execution_summary'):
            all_snippets.append({'text': f"Execution summary: {exec_data['execution_summary']}", 'priority': 2, 'step': 0})
    if rich_gt.get('failure_patterns'):
        failure_data = rich_gt['failure_patterns']
        all_snippets.append({'text': f"Total failures: {failure_data.get('total_failures', 0)}", 'priority': 2, 'step': 0})
        if failure_data.get('max_replanning_reached'):
            all_snippets.append({'text': 'Maximum replanning attempts reached', 'priority': 1, 'step': 999})
        if failure_data.get('stuck_in_loop'):
            all_snippets.append({'text': 'Robot got stuck in repetitive failure loop', 'priority': 1, 'step': 998})
        if failure_data.get('failures'):
            failures = failure_data['failures']
            for (i, failure) in enumerate(failures):
                all_snippets.append({'text': f"Failed: {failure['action']} - {failure['reason']}", 'priority': 2, 'step': i + 1})
    if rich_gt.get('evidence_based_facts'):
        facts = rich_gt['evidence_based_facts']
        for (i, fact) in enumerate(facts):
            all_snippets.append({'text': fact, 'priority': 2, 'step': i + 100})
    if rich_gt.get('success_indicators'):
        success_data = rich_gt['success_indicators']
        all_snippets.append({'text': f"Task completed: {success_data.get('task_completed', False)}", 'priority': 1, 'step': 0})
        if success_data.get('reasons_for_failure'):
            for (i, reason) in enumerate(success_data['reasons_for_failure']):
                all_snippets.append({'text': f'Failure reason: {reason}', 'priority': 1, 'step': 900 + i})
        if success_data.get('primary_failure_cause'):
            all_snippets.append({'text': f"Primary cause: {success_data['primary_failure_cause']}", 'priority': 1, 'step': 950})
    if question_keywords:
        relevant_snippets = []
        for snippet in all_snippets:
            text_lower = snippet['text'].lower()
            if any((keyword in text_lower for keyword in question_keywords)):
                relevant_snippets.append(snippet)
        if relevant_snippets:
            all_snippets = relevant_snippets
    all_snippets.sort(key=lambda x: (x['step'], x['priority']))
    concept_groups = {'task_success': [], 'task_failure': [], 'navigation_actions': [], 'object_interactions': [], 'system_status': [], 'agent_position': []}
    for snippet in all_snippets:
        text_lower = snippet['text'].lower()
        if any((term in text_lower for term in ['achieved', 'successfully completed', 'task completed: true'])):
            concept_groups['task_success'].append(snippet)
        elif any((term in text_lower for term in ['failed to achieve', 'did not successfully', 'task completed: false'])):
            concept_groups['task_failure'].append(snippet)
        elif any((term in text_lower for term in ['navigate', 'went to', 'moved to'])):
            concept_groups['navigation_actions'].append(snippet)
        elif any((term in text_lower for term in ['picked up', 'placed', 'mug', 'cup'])):
            concept_groups['object_interactions'].append(snippet)
        elif any((term in text_lower for term in ['position', 'rotation', 'coordinates'])):
            concept_groups['agent_position'].append(snippet)
        else:
            concept_groups['system_status'].append(snippet)
    final_snippets = []
    if concept_groups['task_failure']:
        task_failures = sorted(concept_groups['task_failure'], key=lambda x: x['step'])
        final_snippets.append(task_failures[-1])
    elif concept_groups['task_success']:
        task_successes = sorted(concept_groups['task_success'], key=lambda x: x['step'])
        final_snippets.append(task_successes[-1])
    for category in ['navigation_actions', 'object_interactions']:
        if concept_groups[category]:
            sorted_actions = sorted(concept_groups[category], key=lambda x: (x['step'], x['priority']))
            final_snippets.extend(sorted_actions[-2:])
    if concept_groups['system_status']:
        sorted_status = sorted(concept_groups['system_status'], key=lambda x: x['step'])
        final_snippets.append(sorted_status[-1])
    if concept_groups['agent_position']:
        sorted_positions = sorted(concept_groups['agent_position'], key=lambda x: x['step'])
        final_snippets.append(sorted_positions[-1])
    final_snippets.sort(key=lambda x: (x['step'], x['priority']))
    result_texts = [s['text'] for s in final_snippets[:k]]
    return '\n'.join(result_texts)
