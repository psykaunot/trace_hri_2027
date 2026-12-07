"""
TRACE Experiments - Full Task Execution with Configurable Parameters

This script runs complete robot task execution experiments with configurable:
- Memory method: flat or scripted control (via MEMORY_METHOD env var)
- Prompting method: react, cot, or baseline
- Extraction method: llm

All experiment artifacts are written locally.
"""
import os
import sys
import argparse
import json
import traceback
import time
import subprocess
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).parent))

def resolve_task_key(requested: str, dataset: dict) -> str:
    """Resolve task key from various input formats"""
    if requested in dataset:
        return requested
    if requested.isdigit():
        alt = f'Task {requested}'
        if alt in dataset:
            return alt
    name_map = {}
    folder_map = {}
    for (k, v) in dataset.items():
        nm = v.get('name', '').strip().lower()
        if nm and nm not in name_map:
            name_map[nm] = k
        fm = v.get('folder_name', '').strip().lower()
        if fm and fm not in folder_map:
            folder_map[fm] = k
    lowered = requested.strip().lower().replace('_', ' ')
    if lowered in name_map:
        return name_map[lowered]
    compact = lowered.replace(' ', '')
    for (fm, k) in folder_map.items():
        if fm.replace(' ', '') == compact:
            return k
    raise ValueError(f"Task '{requested}' not found. Available: {', '.join(sorted(dataset.keys()))}")

def load_predefined_questions(task_key: str, questions_path: Path) -> list[str]:
    """Load pre-defined human questions from disk."""
    dataset = json.loads(questions_path.read_text())
    resolved_key = resolve_task_key(task_key, dataset)
    questions = dataset.get(resolved_key, {}).get('questions', [])
    if not questions:
        raise ValueError(f"No questions found for task '{resolved_key}' in {questions_path}")
    return questions

def speak_text(text: str) -> None:
    """Best-effort TTS using system tools available on Linux."""
    msg = (text or '').strip()
    if not msg:
        return
    msg = msg[:500]
    for cmd in (['espeak-ng', msg], ['espeak', msg]):
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except Exception:
            continue

def _parse_plan_file(plans_path):
    lines = Path(plans_path).read_text().splitlines() if Path(plans_path).exists() else []
    return [l.strip() for l in lines if l.strip().startswith('(') and l.strip().endswith(')')]

def _goal_from_summaries(summaries_dir):
    import re
    steps = sorted(Path(summaries_dir).glob('step_*_flat_summary.json'), key=lambda f: int(re.search('step_(\\d+)_', f.name).group(1)))
    if not steps:
        return False
    data = json.load(open(steps[-1]))
    flat = data.get('flat_summary', {}).get('raw_data', {})
    val = flat.get('task_completed')
    return bool(val)

def _build_action_log_text(exec_log_path, goal_desc, plan, goal_achieved):
    import re
    text = f'Goal: {goal_desc}\nPlan: {plan}\n'
    pattern = re.compile("\\[TIMING\\] Step (\\d+)/\\d+ action='([^']+)' .* status=(\\w+)")
    if Path(exec_log_path).exists():
        for line in Path(exec_log_path).read_text().splitlines():
            m = pattern.search(line)
            if m:
                (step, action, status) = m.groups()
                text += f'Step {step}: {action} -> {status}\n'
    text += f"Task completed: {('yes' if goal_achieved else 'no')}\n"
    return text

def main():
    _run_start = time.time()
    parser = argparse.ArgumentParser(description='TRACE Experiments - Full Task Execution')
    parser.add_argument('--resume', type=str, default=None, metavar='OUTPUT_DIR', help='Skip simulation and resume Q&A from an existing output folder')
    parser.add_argument('--task', type=str, default=None, help='Task name or number (required without --resume)')
    parser.add_argument('--model', type=str, default=None, help='Served model identifier')
    parser.add_argument('--prompting-method', type=str, default=None, choices=['react', 'cot', 'baseline'], help='Prompting method (required without --resume)')
    parser.add_argument('--extraction-method', type=str, default=None, choices=['llm'], help='Extraction method (required without --resume)')
    parser.add_argument('--memory-method', type=str, default=None, choices=['flat', 'none'], help='Memory method (required without --resume)')
    parser.add_argument('--output-dir', type=str, default=None, help='Output directory for results (required without --resume)')
    parser.add_argument('--headless', action='store_true', help='Run in headless mode')
    parser.add_argument('--audio', action='store_true', help='Enable microphone and speech in the graphical Q&A interface')
    parser.add_argument('--response-mode', type=str, default='standard', choices=['standard', 'status'], help='Accepted for compatibility; this script keeps standard QA behavior')
    parser.add_argument('--live-logs', action='store_true', help='Stream execution logs to terminal (default true in this script)')
    parser.add_argument('--no-qa', action='store_true', help='Skip Q&A and evaluation phase (testing mode)')
    args = parser.parse_args()
    from utils.serialization_utils import json_load
    from thor_utils.controller_utils import MetaController
    from LLM_utils.adaptive_planner import AdaptiveLLMPlanner
    from llm_evaluation.robot_explainer import RobotExplainer
    from llm_evaluation.objective_evaluator import ObjectiveEvaluator
    from llm_evaluation.evaluation_results import EvaluationResultsManager
    from llm_evaluation.detailed_logger import DetailedLogger
    from reflect_utils.task_utils import generate_video
    from reflect_utils.utils import check_task_success
    backend = os.environ.get('LLM_BACKEND', 'vllm').strip().lower()
    if backend not in {'vllm', 'ollama', 'gemini'}:
        parser.error(f"Unsupported LLM_BACKEND '{backend}'. Use one of: vllm, ollama, gemini.")
    _resume_cfg = None
    if args.resume:
        _cfg_file = Path(args.resume) / 'experiment_config.json'
        if not _cfg_file.exists():
            parser.error(f'--resume: no experiment_config.json found in {args.resume}')
        _resume_cfg = json.load(open(_cfg_file))
        args.task = args.task or _resume_cfg['task_name']
        args.model = args.model or _resume_cfg.get('model', 'qwen3:8b')
        args.memory_method = args.memory_method or _resume_cfg['memory_method']
        args.prompting_method = args.prompting_method or _resume_cfg['prompting_method']
        args.extraction_method = args.extraction_method or _resume_cfg['extraction_method']
        if args.output_dir is None:
            args.output_dir = args.resume
    else:
        for (attr, flag) in [('task', '--task'), ('model', '--model'), ('prompting_method', '--prompting-method'), ('extraction_method', '--extraction-method'), ('memory_method', '--memory-method'), ('output_dir', '--output-dir')]:
            if getattr(args, attr) is None:
                parser.error(f'{flag} is required when --resume is not specified')
    if args.memory_method not in ('flat', 'none'):
        parser.error('This release accepts flat memory or scripted control only')
    task_plan_dataset = json_load(str(Path(__file__).parent / 'task_plans.json'))
    resolved_key = resolve_task_key(args.task, task_plan_dataset)
    task_cfg = task_plan_dataset[resolved_key]
    os.environ['MEMORY_METHOD'] = args.memory_method
    if backend == 'vllm':
        robot_model_name = args.model
        base_reasoning_model = args.model
        evaluator_model = args.model
        summariser_model = args.model
    else:
        robot_model_name = args.model
        base_reasoning_model = args.model
        evaluator_model = args.model
        summariser_model = args.model
    config = {'task_name': resolved_key, 'folder_name': task_cfg.get('folder_name', task_cfg.get('name')), 'model': robot_model_name, 'llm_backend': backend, 'memory_method': args.memory_method, 'prompting_method': args.prompting_method, 'extraction_method': args.extraction_method, 'output_dir': str(args.output_dir), 'timestamp': datetime.now().isoformat()}
    print(f"\n{'=' * 80}")
    print('TRACE EXPERIMENT')
    print(f"{'=' * 80}")
    print(f"Task: {resolved_key} ({config['folder_name']})")
    print(f'Model: {robot_model_name}')
    print(f'Base Reasoning Model: {base_reasoning_model}')
    print(f'Summariser Model: {summariser_model}')
    print(f'Text backend: {backend}')
    print(f'Memory: {args.memory_method}')
    print(f'Prompting: {args.prompting_method}')
    print(f'Extraction: {args.extraction_method}')
    print(f'Evaluator Model: {evaluator_model}')
    print(f'Output: {args.output_dir}')
    print(f"Audio: {('enabled' if args.audio else 'disabled')}")
    print(f"{'=' * 80}\n")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ['RUN_OUTPUT_DIR'] = str(output_dir.resolve())
    detailed_logger = DetailedLogger(output_dir, task_cfg['name'])
    print('Initializing LLM wrappers...')
    if backend == 'vllm':
        from LLM_utils.vllm_wrapper import VLLMWrapper
        reasoning_url = os.environ.get('VLLM_BASE_URL_REASONING', os.environ.get('VLLM_BASE_URL', 'http://127.0.0.1:8000'))
        evaluator_url = os.environ.get('VLLM_BASE_URL_EVALUATOR', reasoning_url)
        summariser_url = os.environ.get('VLLM_BASE_URL_SUMMARISER', reasoning_url)
        print(f'vLLM URLs -> reasoning: {reasoning_url} | summariser: {summariser_url} | evaluator: {evaluator_url}')
        served_reasoning_model = os.environ.get('SERVED_MODEL_NAME_REASONING', base_reasoning_model)
        served_summariser_model = os.environ.get('SERVED_MODEL_NAME_SUMMARISER', summariser_model)
        served_evaluator_model = os.environ.get('SERVED_MODEL_NAME_EVALUATOR', served_reasoning_model)
        print(f'vLLM served models -> reasoning: {served_reasoning_model} | summariser: {served_summariser_model} | evaluator: {served_evaluator_model}')

        def make_vllm_wrapper(model_name: str, base_url: str):
            prev = os.environ.get('VLLM_BASE_URL')
            os.environ['VLLM_BASE_URL'] = base_url
            try:
                return VLLMWrapper(model_name, remove_think_tags=True)
            finally:
                if prev is None:
                    os.environ.pop('VLLM_BASE_URL', None)
                else:
                    os.environ['VLLM_BASE_URL'] = prev
        base_reasoning_llm = make_vllm_wrapper(served_reasoning_model, reasoning_url)
        evaluator_llm = make_vllm_wrapper(served_evaluator_model, evaluator_url)
        evaluator_llm.think_mode = False
        try:
            eval_max_tokens = int(os.environ.get('VLLM_EVALUATOR_MAX_TOKENS', '2000'))
            if eval_max_tokens > 0:
                evaluator_llm.params['max_tokens'] = eval_max_tokens
                print(f'[EVAL] evaluator max_tokens={eval_max_tokens}')
        except (TypeError, ValueError):
            pass
        summariser_llm = make_vllm_wrapper(served_summariser_model, summariser_url)
        try:
            summariser_max_tokens = int(os.environ.get('VLLM_SUMMARISER_MAX_TOKENS', '128'))
            if summariser_max_tokens > 0:
                current_max = summariser_llm.params.get('max_tokens')
                summariser_llm.params['max_tokens'] = min(current_max, summariser_max_tokens) if current_max else summariser_max_tokens
        except (TypeError, ValueError):
            pass
        try:
            summariser_context = int(os.environ.get('VLLM_SUMMARISER_CONTEXT', '2048'))
            if summariser_context > 0:
                summariser_llm.max_context = summariser_context
        except (TypeError, ValueError):
            pass
    elif backend == 'ollama':
        from LLM_utils.ollama_wrapper import OllamaWrapper
        ollama_host = os.environ.get('OLLAMA_HOST', 'http://localhost:11434')
        print(f'Ollama host: {ollama_host}')
        print(f'Ollama model (reasoning/evaluator/summariser): {base_reasoning_model}')
        base_reasoning_llm = OllamaWrapper(base_reasoning_model, remove_think_tags=True)
        evaluator_llm = OllamaWrapper(evaluator_model, remove_think_tags=True)
        summariser_llm = OllamaWrapper(summariser_model, remove_think_tags=True)
    else:
        from LLM_utils.gemni_wrapper import GeminiWrapper
        gemini_model = os.environ.get('GEMINI_MODEL', base_reasoning_model)
        print(f'Gemini model (reasoning/evaluator/summariser): {gemini_model}')
        base_reasoning_llm = GeminiWrapper(model_name=gemini_model)
        evaluator_llm = GeminiWrapper(model_name=gemini_model)
        summariser_llm = GeminiWrapper(model_name=gemini_model)
    robot_reasoning_llm = base_reasoning_llm
    planner = AdaptiveLLMPlanner(llm_wrapper=base_reasoning_llm, logger=detailed_logger)
    if args.resume:
        summaries_dir = output_dir / 'flat_summaries'
        summaries_dir.mkdir(parents=True, exist_ok=True)
        actual_task_name = _resume_cfg.get('folder_name') or task_cfg.get('folder_name') or resolved_key
        goal_achieved = _goal_from_summaries(summaries_dir)
        execution_error = None
        plan = _parse_plan_file(output_dir / 'plans.txt')
        step_timing_log = []
        _sim_dur = 0.0
        _task_root = None
        goal_desc = task_cfg.get('name', resolved_key)
        action_log_text = _build_action_log_text(output_dir / 'execution_log.txt', goal_desc, plan, goal_achieved)
        print(f'\n[RESUME] folder={actual_task_name} | goal_achieved={goal_achieved} | plan steps={len(plan)}')
    else:
        mc = MetaController(task_cfg['scene'], llm_wrapper=base_reasoning_llm, headless=args.headless)
        mc.shared_llm_wrapper = summariser_llm if args.memory_method == 'flat' else None
        mc.set_up_failure_scenario(task_cfg)
        print('\nExecuting task plan...')
        plan = planner._fix_open_before_pick(task_cfg['actions'])
        mc.taskUtil.success_condition = task_cfg['success_condition']
        mc.display_task_text = task_cfg.get('name', resolved_key)
        planner.reset_attempts()
        execution_error = None
        _sim_start = time.time()
        _done_event = __import__('threading').Event()
        _exec_err_box = [None]

        def _run_plan():
            if args.live_logs:
                try:
                    mc.execute_plan(plan, planner)
                except Exception as _e:
                    traceback.print_exc()
                    _exec_err_box[0] = str(_e)
            else:
                _sim_log_path = output_dir / 'execution_log.txt'
                _orig_stdout = sys.stdout
                with open(_sim_log_path, 'w') as _sim_log:
                    sys.stdout = _sim_log
                    try:
                        mc.execute_plan(plan, planner)
                    except Exception as _e:
                        _exec_err_box[0] = str(_e)
                    finally:
                        sys.stdout = _orig_stdout
            _done_event.set()
        import threading as _threading
        _plan_thread = _threading.Thread(target=_run_plan, daemon=True)
        _plan_thread.start()
        _task_root = None
        if not args.headless:
            try:
                from utils.task_view import run_task_view
                _task_root = run_task_view(task_name=task_cfg.get('name', resolved_key), frame_source=mc, done_event=_done_event)
            except Exception as e:
                print(f'[task_view] failed to open follow-camera window: {e}')
                _done_event.wait()
        else:
            _done_event.wait()
        if _task_root:
            try:
                _task_root.withdraw()
            except Exception:
                pass
        _plan_thread.join()
        mc.taskUtil.plan_dump.flush()
        mc.taskUtil.plan_dump.close()
        if _exec_err_box[0]:
            execution_error = _exec_err_box[0]
            print(f'[EXECUTION_ERROR] Task execution failed: {execution_error}')
            print('[CONTINUE] Proceeding to evaluation phase...')
        else:
            print('Task execution completed successfully')
        _sim_dur = time.time() - _sim_start
        print(f'[TIMING] Total simulation phase: {_sim_dur:.2f}s ({_sim_dur / 60:.1f} min)')
        task_idx = task_cfg.get('task_idx', int(resolved_key.split()[1]))
        if task_idx <= 10:
            goal_achieved = check_task_success(task_idx, mc.controller.last_event)
        else:
            goal_achieved = not bool(execution_error)
        print(f"Goal condition check: {('ACHIEVED' if goal_achieved else 'NOT ACHIEVED')}")
        try:
            import cv2
            cv2.destroyAllWindows()
        except Exception:
            pass
        try:
            mc.controller.stop()
        except Exception:
            pass
        print('\nGenerating video...')
        generate_video(mc.taskUtil, recovery_video=False)
        actual_task_name = mc.taskUtil.specific_folder_name
        if task_cfg.get('folder_name') != actual_task_name:
            print(f"Task folder updated: {task_cfg.get('folder_name')} -> {actual_task_name}")
        summaries_dir = output_dir / 'flat_summaries'
        summaries_dir.mkdir(parents=True, exist_ok=True)
        final_steps = sorted(summaries_dir.glob('step_*_flat_summary.json'), key=lambda f: int(f.stem.split('_')[1]))
        if final_steps:
            with open(final_steps[-1]) as f:
                final_data = json.load(f)
            flat_raw = final_data.get('flat_summary', {}).get('raw_data', {})
            flat_raw['task_completed'] = goal_achieved
            flat_raw['task_status'] = 'completed' if goal_achieved else 'not completed'
            with open(final_steps[-1], 'w') as f:
                json.dump(final_data, f)
            print(f'Patched final summary with goal_achieved={goal_achieved}')
        action_log = getattr(mc.taskUtil, 'action_log', [])
        step_timing_log = getattr(mc.taskUtil, 'step_timing_log', [])
        goal_desc = getattr(mc.taskUtil, 'nl_instruction', '') or getattr(mc.taskUtil, 'success_condition', '') or task_cfg.get('name', '')
        action_log_text = f'Goal: {goal_desc}\n'
        action_log_text += f'Plan: {plan}\n'
        for entry in action_log:
            line = f"Step {entry['step']}: {entry['action']} -> {entry['status']}"
            if entry.get('reason'):
                line += f" (reason: {entry['reason']})"
            action_log_text += line + '\n'
        task_completed = goal_achieved if not execution_error else False
        action_log_text += f"Task completed: {('yes' if task_completed else 'no')}\n"
        if execution_error:
            action_log_text += f'Execution error: {execution_error}\n'
    qa_pairs = []
    total_answer_gen_time = 0.0
    total_eval_time = 0.0
    _qa_phase_dur = 0.0
    if args.no_qa:
        print('\nQ&A phase skipped (--no-qa).')
    else:
        print('\nLoading human questions...')
        questions_path = Path(__file__).parent / 'human_questions.json'
        if not questions_path.exists():
            raise FileNotFoundError(f'{questions_path.name} not found. This pipeline requires predefined questions and does not use HumanLLM fallback.')
        questions = load_predefined_questions(resolved_key, questions_path)
        print(f'Loaded {len(questions)} pre-defined questions from {questions_path.name}')
        questions_path_out = output_dir / 'human_questions.txt'
        questions_text = '\n'.join((f'{i + 1}. {q}' for (i, q) in enumerate(questions)))
        questions_path_out.write_text(questions_text)
        print(f'\nInitializing evaluator with {args.extraction_method} extraction...')
        evaluator = ObjectiveEvaluator(summaries_dir=str(summaries_dir), llm_wrapper=evaluator_llm, task_name=actual_task_name, plan_actions=plan, extraction_method=args.extraction_method)
        results_manager = EvaluationResultsManager(task_name=actual_task_name)
        _ = results_manager
        whisper_model = None
        if args.audio:
            from utils.audio import load_whisper, speak
            print('Loading speech recognition model (Whisper small)...')
            whisper_model = load_whisper('small')
            speak_fn = speak
        else:
            speak_fn = speak_text if not args.headless else None
        if args.memory_method == 'none':
            _task_label = task_cfg.get('name', resolved_key)
            _completed = goal_achieved
            _no_mem_templates = {'q1': f'My goal was to {_task_label}.', 'q2': "I don't have evidence about why I chose my first action.", 'q3': 'I cannot provide details about the sequence of actions I followed.', 'q4_success': 'Yes, I successfully completed the task.', 'q4_failure': 'No, I was unable to complete the task.', 'q5_success': 'I cannot provide details about what contributed to completing the task.', 'q5_failure': "I don't have evidence about what prevented successful completion."}

            def _answer_fn(question: str) -> str:
                q = question.strip().lower()
                if 'overall goal' in q or 'what was your goal' in q:
                    return _no_mem_templates['q1']
                if 'first action' in q:
                    return _no_mem_templates['q2']
                if 'sequence' in q or 'modify' in q:
                    return _no_mem_templates['q3']
                if 'able to complete' in q or 'complete your task' in q:
                    return _no_mem_templates['q4_success'] if _completed else _no_mem_templates['q4_failure']
                if 'prevented' in q or 'went wrong' in q:
                    return _no_mem_templates['q5_failure']
                if 'contributed' in q or 'successfully' in q:
                    return _no_mem_templates['q5_success']
                return 'I cannot provide details about this.'
        else:
            print(f'Initializing robot explainer with {args.prompting_method} method...')
            robot_explainer = RobotExplainer(robot_reasoning_llm, summaries_dir=str(summaries_dir), method=args.prompting_method, action_log=action_log_text)

            def _answer_fn(question: str) -> str:
                return robot_explainer.generate_explanation(question, actual_task_name)
        print('\nStarting Q&A phase...')
        _qa_phase_start = time.time()
        if args.headless:
            gui_pairs = []
            for question in questions[:8]:
                started = time.time()
                answer = _answer_fn(question)
                gui_pairs.append({'question': question, 'answer': answer, 'gen_time': time.time() - started})
        else:
            from utils.qa_gui import run_qa_window
            gui_pairs = run_qa_window(task_name=actual_task_name or resolved_key, questions=questions[:8], answer_fn=_answer_fn, audio_mode=args.audio, whisper_model=whisper_model, speak_fn=speak_fn, root=_task_root)
        if _task_root:
            try:
                _task_root.destroy()
            except Exception:
                pass
        _qa_phase_dur = time.time() - _qa_phase_start
        print(f'[TIMING] Total Q&A phase: {_qa_phase_dur:.2f}s ({_qa_phase_dur / 60:.1f} min)')
        print('\n' + '=' * 80)
        print('POST-Q&A EVALUATION')
        print('=' * 80)
        if args.memory_method == 'none':
            print('Evaluation skipped (memory_method=none).')
            for pair in gui_pairs:
                total_answer_gen_time += pair.get('gen_time', 0.0)
                qa_pairs.append({'question': pair['question'], 'answer': pair['answer'], 'evaluation': None})
        else:
            print('Evaluating answers against objective metrics...')
            for (i, pair) in enumerate(gui_pairs, 1):
                q = pair['question']
                answer = pair['answer']
                total_answer_gen_time += pair.get('gen_time', 0.0)
                q_short = q if len(q) <= 120 else q[:117] + '...'
                print(f'[EVAL] Q{i}: {q_short}')
                _eval_start = time.time()
                evaluation = evaluator.evaluate_explanation(q, answer)
                _eval_dur = time.time() - _eval_start
                total_eval_time += _eval_dur
                fa = evaluation.get('factual_accuracy')
                ic = evaluation.get('information_completeness')
                rc = evaluation.get('response_compatibility')
                print(f'[EVAL] Q{i} scores -> factual={fa} info={ic} coverage={rc}')
                print(f'[TIMING] Q{i} evaluation: {_eval_dur:.2f}s')
                qa_pairs.append({'question': q, 'answer': answer, 'evaluation': evaluation})
    total_runtime = time.time() - _run_start
    other_in_qa = max(0.0, _qa_phase_dur - total_answer_gen_time - total_eval_time)
    combined_known = _sim_dur + _qa_phase_dur
    qa_count = max(len(qa_pairs), 1)
    print('\n' + '=' * 80)
    print('PHASE TIMING BREAKDOWN')
    print('=' * 80)
    print(f'Total runtime:                {total_runtime:.2f}s ({total_runtime / 60:.1f} min)')
    print(f'Simulation phase:             {_sim_dur:.2f}s ({(_sim_dur / total_runtime * 100 if total_runtime else 0):.1f}%)')
    print(f'Q&A phase:                    {_qa_phase_dur:.2f}s ({(_qa_phase_dur / total_runtime * 100 if total_runtime else 0):.1f}%)')
    print(f'  - Answer generation total:  {total_answer_gen_time:.2f}s ({(total_answer_gen_time / _qa_phase_dur * 100 if _qa_phase_dur else 0):.1f}% of Q&A)')
    print(f'  - Evaluation total:         {total_eval_time:.2f}s ({(total_eval_time / _qa_phase_dur * 100 if _qa_phase_dur else 0):.1f}% of Q&A)')
    print(f'  - Other Q&A overhead:       {other_in_qa:.2f}s ({(other_in_qa / _qa_phase_dur * 100 if _qa_phase_dur else 0):.1f}% of Q&A)')
    print(f'Average per answer:           {total_answer_gen_time / qa_count:.2f}s')
    print(f'Average per evaluation:       {total_eval_time / qa_count:.2f}s')
    print(f'Known phases (sim+Q&A):       {combined_known:.2f}s ({(combined_known / total_runtime * 100 if total_runtime else 0):.1f}%)')
    print('=' * 80 + '\n')
    planning_log = planner.get_planning_log()
    planning_summary = planner.get_planning_summary()

    def _to_float(val, default=0.0):
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    def _eval_dict(qa):
        return qa.get('evaluation') or {}
    avg_factual = sum((_to_float(_eval_dict(qa).get('factual_accuracy', 0)) for qa in qa_pairs)) / max(len(qa_pairs), 1)
    avg_info = sum((_to_float(_eval_dict(qa).get('information_completeness', 0)) for qa in qa_pairs)) / max(len(qa_pairs), 1)
    avg_response = sum((_to_float(_eval_dict(qa).get('response_compatibility', 0)) for qa in qa_pairs)) / max(len(qa_pairs), 1)
    print(f"\n{'=' * 80}")
    print('EXPERIMENT RESULTS')
    print(f"{'=' * 80}")
    print(f'Avg Factual Accuracy:         {avg_factual:.3f}')
    print(f'Avg Information Completeness: {avg_info:.3f}')
    print(f'Avg Response Compatibility:        {avg_response:.3f}')
    print(f"{'=' * 80}\n")
    stamp = time.strftime('%Y%m%d_%H%M%S')
    session_summary = {'task_name': actual_task_name, 'resolved_key': resolved_key, 'config': config, 'qa_pairs': qa_pairs, 'planning_log': planning_log, 'planning_summary': planning_summary, 'step_timing_log': step_timing_log, 'execution_error': execution_error, 'aggregate_metrics': {'avg_factual_accuracy': avg_factual, 'avg_information_completeness': avg_info, 'avg_response_compatibility': avg_response}, 'timing_breakdown': {'total_runtime_seconds': total_runtime, 'simulation_phase_seconds': _sim_dur, 'qa_phase_seconds': _qa_phase_dur, 'answer_generation_total_seconds': total_answer_gen_time, 'evaluation_total_seconds': total_eval_time, 'qa_overhead_other_seconds': other_in_qa, 'average_answer_generation_seconds': total_answer_gen_time / qa_count, 'average_evaluation_seconds': total_eval_time / qa_count}}
    evaluation_results_dir = output_dir / 'evaluation_results'
    evaluation_results_dir.mkdir(parents=True, exist_ok=True)
    session_summary_file = evaluation_results_dir / f'session_summary_{stamp}.json'
    with open(session_summary_file, 'w') as f:
        json.dump(session_summary, f, indent=2)
    print(f'Saved session summary to {session_summary_file}')
    backend_call_log = getattr(base_reasoning_llm, 'call_log', [])
    backend_total = sum((e['dur'] for e in backend_call_log))
    if backend_call_log:
        print(f'[{backend.upper()}] {len(backend_call_log)} calls, total {backend_total:.2f}s, avg {backend_total / len(backend_call_log):.2f}s')
    step_timing_file = output_dir / f'step_timing_{stamp}.json'
    with open(step_timing_file, 'w') as f:
        json.dump({'task_name': actual_task_name, 'resolved_key': resolved_key, 'step_timing_log': step_timing_log, 'backend': backend, 'backend_call_log': backend_call_log}, f, indent=2)
    print(f'Saved step timing log to {step_timing_file}')
    config_file = output_dir / 'experiment_config.json'
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"\n{'=' * 80}")
    print('EXPERIMENT COMPLETE')
    print(f"{'=' * 80}\n")
if __name__ == '__main__':
    main()
