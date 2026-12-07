"""Run final-image and selected-history comparisons with paired memory conditions."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from . import analysis, frames, inputs, judge

CONFIG = inputs.read_json(Path(__file__).with_name('protocol.json'))
ARMS = {'scene': ('vision_scene', 'vision_scene_memory'),
        'history': ('vision_history', 'vision_history_memory')}


def post(url, payload):
    req = Request(url, json.dumps(payload).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=900) as response:
        return json.load(response)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as tmp:
        try:
            json.dump(value, tmp)
            tmp.close()
            os.link(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def select(args):
    chosen = {}
    for episode in CONFIG['selected']:
        folder = args.data / 'runs' / episode / 'ego_img'
        images = sorted(folder.glob('img_step_*.png'), key=lambda p: int(p.stem.split('_')[-1]))
        entries = [dict(step=int(p.stem.split('_')[-1]), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in images]
        comparisons = []
        for i, (a, b) in enumerate(zip(images, images[1:])):
            parts = [dict(type='text', text=frames.USER), inputs.image_part(a), inputs.image_part(b)]
            payload = dict(model='trace-gemma4-e4b', messages=[dict(role='system', content=frames.SYSTEM),
                           dict(role='user', content=parts)], temperature=0, seed=42, max_tokens=384,
                           chat_template_kwargs={'enable_thinking': False}, stream=False)
            choice = post(args.url + '/v1/chat/completions', payload)['choices'][0]
            if choice['finish_reason'] != 'stop':
                raise ValueError(f'Incomplete frame comparison in {episode}')
            decision = frames.parse_answer(choice['message']['content'])
            comparisons.append(dict(steps=[entries[i]['step'], entries[i+1]['step']], decision=decision))
        steps = frames.select_frames(entries, comparisons)['selected_steps']
        chosen[episode] = [(f['step'], f['sha256']) for f in entries if f['step'] in steps]
    write(args.out, chosen)


def generate(args, cases):
    selected = inputs.read_json(args.selection) if args.selection else CONFIG['selected']
    for case in cases:
        for i, arm in enumerate(ARMS[args.view]):
            path = args.out / case['episode'] / f"q{case['question_index']}_{arm}.json"
            payload = inputs.request(case, args.data, selected[case['episode']], args.view == 'history', bool(i))
            fingerprint = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
            if path.exists():
                old = inputs.read_json(path)
                if old.get('request_sha256') != fingerprint or not old.get('answer'):
                    raise ValueError(f'Incompatible saved answer in {path}')
                continue
            query = {k: payload[k] for k in ('model', 'messages', 'chat_template_kwargs')}
            token = post(args.url + '/tokenize', dict(**query, add_generation_prompt=True))
            if token['count'] != len(token['tokens']) or token['count'] + payload['max_tokens'] > token['max_model_len']:
                raise ValueError("Selected images exceed the available model context")
            response = post(args.url + '/v1/chat/completions', payload)
            _, answer = judge.response_parts(response)
            if response['usage']['prompt_tokens'] != token['count']:
                raise ValueError("Input token count changed")
            write(path, dict(case_id=case['id'], arm=arm, answer=answer, request_sha256=fingerprint))


def references(data):
    with (data / 'offline_evaluation_v2_1.jsonl').open() as stream:
        for line in stream:
            record = json.loads(line)
            for call in record['calls']:
                message = json.loads(call['payload']['messages'][1]['content'])
                if 'recorded_action_sequence' in message:
                    yield record['key'], dict(question=record['question'], facts=record['facts'],
                                              sequence=message['recorded_action_sequence'])
                    break


def evaluate(args, cases):
    refs = dict(references(args.data))
    for case in cases:
        cache = {}
        ref = refs[case['id']]
        if ref['question'] != case['question']:
            raise ValueError(f"Question mismatch: {case['id']}")
        for arm in ARMS[args.view]:
            relative = Path(case['episode']) / f"q{case['question_index']}_{arm}.json"
            record = inputs.read_json(args.answers / relative)
            if (record['case_id'], record['arm']) != (case['id'], arm):
                raise ValueError(f'Unexpected answer in {relative}')
            path = args.out / relative
            if path.exists():
                old = inputs.read_json(path)
                if any(old.get(k) != v for k, v in record.items()):
                    raise ValueError(f'Incompatible saved evaluation in {path}')
                saved = old['score']
                cache[saved['selector_key']] = saved['selected_ids']
                continue
            score = judge.evaluate(dict(**ref, answer=record['answer']), CONFIG['judge'],
                                   judge.ThinkingJudge(args.url), cache)
            if score['status'] != 'evaluated':
                raise ValueError(f"Evaluation failed for {relative}: {score.get('IC_error')}")
            kept = {k: score[k] for k in (*analysis.METRICS, 'selected_ids', 'selector_key')}
            write(args.out / relative, dict(**record, score=kept))


def summarize(args, cases):
    by_id = {c['id']: c for c in cases}
    results = {}
    for view, arms in ARMS.items():
        records = {}
        for case in cases:
            for arm in arms:
                path = args.scores / case['episode'] / f"q{case['question_index']}_{arm}.json"
                record = inputs.read_json(path)
                if (record['case_id'], record['arm']) != (case['id'], arm):
                    raise ValueError(f'Mismatched score in {path}')
                records[case['id'], arm] = dict(answer=record, score=record['score'])
        results[view] = analysis.summarize(analysis.pair_records(records, by_id, arms))
    adjusted = analysis.holm({view+'/'+metric: results[view]['overall'][metric]['participant_cluster']['exact_signflip_p']
                              for view in ARMS for metric in analysis.METRICS})
    print(json.dumps(dict(experiments=results, overall_holm_p=adjusted), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('select', 'generate', 'evaluate', 'summarize'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--data', type=Path, required=True, help='Extracted user_study_data directory')
        if name != 'summarize':
            cmd.add_argument('--url', required=True, help='vLLM server base URL')
            cmd.add_argument('--out', type=Path, required=True)
        if name in ('generate', 'evaluate'):
            cmd.add_argument('--view', required=True, choices=ARMS)
            cmd.add_argument('--case', help='Single case ID for a smoke run')
        if name == 'generate':
            cmd.add_argument('--selection', type=Path, help='Use newly selected frames')
        if name == 'evaluate':
            cmd.add_argument('--answers', type=Path, required=True)
        if name == 'summarize':
            cmd.add_argument('--scores', type=Path, required=True)
    args = parser.parse_args()
    if hasattr(args, 'url'):
        args.url = args.url.rstrip('/')
    if args.command == 'select':
        return select(args)
    cases = list(inputs.cases(args.data, CONFIG))
    if len(cases) != 160 or {c['id'] for c in cases} != CONFIG['contexts'].keys():
        raise ValueError('Expected the 160 questions in the published comparison')
    if getattr(args, 'case', None):
        cases = [c for c in cases if c['id'] == args.case]
        if not cases:
            parser.error('Unknown case ID')
    return {'generate': generate, 'evaluate': evaluate, 'summarize': summarize}[args.command](args, cases)


if __name__ == '__main__':
    main()
