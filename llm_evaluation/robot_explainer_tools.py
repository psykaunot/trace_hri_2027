"""Read-only retrieval from native flat memory records."""
import json
import re
from pathlib import Path

class RobotExplainerTools:
    def __init__(self, summaries_dir):
        self.summaries_dir = Path(summaries_dir)
        self._cache = {}
        self._refresh_cache_if_needed()

    def _refresh_cache_if_needed(self):
        self._cache = {}
        for path in self.summaries_dir.glob('step_*_flat_summary.json'):
            data = json.loads(path.read_text())
            if data.get('summary_type') != 'flat':
                raise ValueError(f'Unsupported memory format: {path.name}')
            self._cache[int(path.stem.split('_')[1])] = data

    def _extract_unified_data(self, data):
        raw = dict(data['flat_summary']['raw_data'])
        raw['llm_summary'] = data['flat_summary'].get('llm_summary', '')
        return raw

    def _latest(self):
        return self._extract_unified_data(self._cache[max(self._cache)]) if self._cache else {}

    def load_flat_summary(self, step_number):
        if step_number not in self._cache:
            return f'No summary data found for step {step_number}'
        return json.dumps({'step': step_number, **self._extract_unified_data(self._cache[step_number])}, ensure_ascii=False)

    def understand_task_goal(self):
        return self._latest().get('task_goal') or "I don't have a recorded task goal."

    def get_failure_context(self, step_number):
        data = self._cache.get(step_number)
        if not data:
            return 'No summary data found'
        raw = self._extract_unified_data(data)
        return json.dumps({'failure_context': raw.get('failure_context', {}), 'failed_actions': [a for a in raw.get('verified_actions', []) if a.get('success') is False]})

    def search_relevant_steps(self, query, time_range='all'):
        terms = set(re.findall(r'\w+', query.lower()))
        steps = sorted(self._cache)
        if time_range == 'recent':
            steps = steps[-10:]
        found = []
        for step in steps:
            text = self.load_flat_summary(step)
            if terms.intersection(re.findall(r'\w+', text.lower())) or terms.intersection({'task','general','action'}):
                found.append(text)
        return '\n'.join(found[-10:]) or 'No steps found'

    def aggregate_episode_outcome(self):
        raw = self._latest()
        return json.dumps({'task_completed': raw.get('task_completed'), 'task_status': raw.get('task_status', 'unknown')})

    def derive_end_state_facts(self):
        raw = self._latest()
        # Report only explicitly recorded state, never infer object damage or task success.
        return json.dumps({key: raw[key] for key in ('held_objects','task_completed','task_status') if key in raw})
