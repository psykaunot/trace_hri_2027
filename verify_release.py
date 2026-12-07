"""Offline release checks. Does not contact services or execute simulations."""
import argparse
import ast
import importlib
import json
import re
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', action='store_true', help='Also import installed runtime dependencies')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    errors = []
    excluded = {'__pycache__', '.venv', '.git', 'experiment_outputs', 'data', 'logs'}
    files = [p for p in root.rglob('*') if p.is_file() and not excluded.intersection(p.relative_to(root).parts)]
    for path in files:
        rel = path.relative_to(root)
        if path.is_symlink():
            errors.append(f'Symlink: {rel}')
        if path.name == '.env' or path.suffix in {'.pem','.key','.pkl','.xlsx','.pdf','.docx'} or (path.suffix == '.csv' and 'user_study_data' not in rel.parts):
            errors.append(f'Unexpected private/data file: {rel}')
        if path.suffix not in {'.py','.json','.yaml','.md','.txt','.sh','.csv','.jsonl'}:
            continue
        text = path.read_text()
        if path.suffix == '.py':
            try:
                ast.parse(text, filename=str(rel))
            except SyntaxError as exc:
                errors.append(f'Syntax: {rel}: {exc.msg}')
        if re.search(r'/(?:home|Users|extra)/[A-Za-z0-9_.-]+/', text):
            errors.append(f'Personal absolute path: {rel}')
        if re.search(r'[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', text):
            errors.append(f'Email address: {rel}')
    tasks = json.loads((root/'task_plans.json').read_text())
    questions = json.loads((root/'human_questions.json').read_text())
    expected = {f'Task {i}' for i in range(1,17)}
    if set(tasks) != expected or set(questions) != expected:
        errors.append('Task/question IDs must cover exactly 1–16')
    for key in expected:
        if len(questions.get(key,{}).get('questions',[])) != 5:
            errors.append(f'{key}: expected five questions')
    if args.runtime:
        for name in ('thor_utils.controller_utils','memory_creation','llm_evaluation.robot_explainer','llm_evaluation.objective_evaluator','LLM_utils.vllm_wrapper','imageio_ffmpeg'):
            try:
                importlib.import_module(name)
            except Exception as exc:
                errors.append(f'Import {name}: {type(exc).__name__}: {exc}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'PASS: {len(files)} source/configuration files, syntax, 16 tasks, 80 questions, identity-path checks' + (', runtime imports' if args.runtime else ''))
    print('This check does not validate simulator execution, model outputs or hosting-account anonymity.')

if __name__ == '__main__':
    main()
