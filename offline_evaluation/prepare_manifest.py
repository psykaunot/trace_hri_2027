"""Validate and freeze a supplied complete, source-typed reference inventory.

Input is JSONL (optionally gzip), one answer per row. This command never
reconstructs complete evidence from a session's abbreviated legacy fact list.
"""
import argparse
import gzip
import json
from pathlib import Path

KINDS = {'execution_record', 'prescribed_plan', 'task_specification',
         'recorded_outcome', 'stored_memory', 'reconstructed_context'}

def read_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    seen = set()
    for row in rows:
        if not isinstance(row.get('key'), str) or row['key'] in seen:
            raise ValueError('Missing or duplicate answer key')
        seen.add(row['key'])
        for field in ('question', 'answer'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'{row["key"]}: missing/non-text {field}')
        facts = row.get('facts')
        if not isinstance(facts, list) or not facts:
            raise ValueError('A complete typed fact inventory is required')
        ids = set()
        for fact in facts:
            if type(fact.get('id')) is not int or fact['id'] in ids:
                raise ValueError('Missing or duplicate integer fact ID')
            ids.add(fact['id'])
            if fact.get('kind') not in KINDS or not isinstance(fact.get('text'), str):
                raise ValueError('Each fact needs a recognized kind and original text')
            if not isinstance(fact.get('sources'), list) or not fact['sources']:
                raise ValueError('Each fact must retain its source provenance')
    if not rows:
        raise ValueError('Empty manifest')
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = read_rows(args.input)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if args.out.suffix == '.gz' else open
    with opener(args.out, 'xt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'Validated {len(rows)} answers; supplied evidence preserved without truncation.')

if __name__ == '__main__':
    main()
