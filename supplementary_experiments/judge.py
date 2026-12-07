"""Score visual answers with the evidence evaluator used in the rebuttal."""
import copy
import hashlib
import json
import time
import urllib.error
import urllib.request

from offline_evaluation.validation import answer_units, array, obj, validate_result

JUDGE_BUDGET = 8192
JUDGE_THINKING_BUDGET = 2048

def response_parts(body):
    choice = body["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("Incomplete output, including possible unfinished thinking")
    message = choice["message"]
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    content = message.get("content")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError("Missing captured reasoning; thinking-on not verified")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Missing final answer; never substitute reasoning")
    if any(tag in content for tag in ("<think>", "</think>", "<|channel>", "<channel|>")):
        raise ValueError("Reasoning boundaries leaked into the final answer")
    return reasoning, content

def tighten_coverage(schema):
    result = copy.deepcopy(schema)
    coverage = result.get("properties", {}).get("coverage")
    if coverage is None:
        return result
    for key, entry in coverage["properties"].items():
        quotes = entry["properties"]["answer_quote"]["enum"]
        nonempty = [q for q in quotes if q.strip()]
        if not nonempty:
            raise ValueError("No valid coverage quotes")
        branches = []
        for status, allowed in (("covered", nonempty), ("not_covered", [""])):
            branch = copy.deepcopy(entry)
            branch["properties"]["status"]["enum"] = [status]
            branch["properties"]["answer_quote"]["enum"] = allowed
            branches.append(branch)
        coverage["properties"][key] = {"anyOf": branches}
    return result

class ThinkingJudge:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.calls = []

    def call(self, system, user, schema):
        payload = dict(model="qwen3:8b", messages=[dict(role="system", content=system),
            dict(role="user", content=user)], temperature=0.0, top_p=0.9,
            max_tokens=JUDGE_BUDGET, stream=False,
            thinking_token_budget=JUDGE_THINKING_BUDGET,
            chat_template_kwargs={"enable_thinking": True},
            response_format={"type": "json_schema", "json_schema": {
                "name": "study_evidence", "strict": True, "schema": tighten_coverage(schema)}})
        call = dict(payload=payload, started=time.time())
        self.calls.append(call)
        try:
            req = urllib.request.Request(self.url + "/v1/chat/completions",
                json.dumps(payload).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=900) as response:
                body = json.load(response)
            call["response"] = body
            _, content = response_parts(body)
            parsed = json.loads(content)
            import jsonschema
            jsonschema.validate(parsed, tighten_coverage(schema))
            return parsed
        except Exception as exc:
            call["error"] = repr(exc)
            if isinstance(exc, urllib.error.HTTPError):
                call["error_body"] = exc.read().decode(errors="replace")
            raise
        finally:
            call["elapsed"] = time.time() - call["started"]


def sentence_schema(ids):
    # Encode the existing evidence requirement in constrained generation too.
    branches=[]
    for status in ('supported','contradicted','unverifiable','nonfactual'):
        refs=array({'type':'integer','enum':ids})
        refs.update({'minItems':1} if status in ('supported','contradicted') else {'maxItems':0})
        branches.append(obj({'status':{'type':'string','enum':[status]},'reference_ids':refs}))
    return {'anyOf':branches}

def evaluate(row,prompts,judge,cache):
    if not row['answer'].strip():
        raise ValueError("Empty final model answer")
    facts = [dict(id=f['id'], text=f['text']) for f in row['facts']]
    ids = [f['id'] for f in facts]
    units = answer_units(row['answer'])
    sentences = {str(i): unit for i, unit in enumerate(units, 1)}
    schema = obj({
        'sentence_judgements': obj({i: sentence_schema(ids) for i in sentences}),
        'addresses_question': {'type': 'boolean'},
        'relevance_quote': {'type': 'string', 'enum': [''] + units},
    })
    claim_input = dict(instruction=prompts['claim_instruction'], question=row['question'],
                       answer=row['answer'], answer_sentences=sentences, facts=facts,
                       recorded_action_sequence=row['sequence'])
    judgment = judge.call(prompts['judge_system'], json.dumps(claim_input, ensure_ascii=False), schema)
    parsed = dict(coverage=[], claims=[dict(answer_quote=t, **judgment['sentence_judgements'][i])
                                      for i, t in sentences.items()],
                  addresses_question=judgment['addresses_question'], relevance_quote=judgment['relevance_quote'])
    validate_result(row, [], parsed)
    selector = dict(instruction=prompts['selector_instruction'], question=row['question'], facts=facts)
    key = hashlib.sha256(json.dumps(selector, sort_keys=True).encode()).hexdigest()
    if key not in cache:
        schema = obj({'selected_ids': array({'type': 'integer', 'enum': ids})})
        chosen = judge.call(prompts['selector_system'], json.dumps(selector, ensure_ascii=False), schema)['selected_ids']
        if len(chosen) != len(set(chosen)):
            raise ValueError("Duplicate selected fact")
        cache[key] = chosen
    selected = cache[key]
    if selected:
        entry = obj({'status': {'type': 'string', 'enum': ['covered', 'not_covered']},
                     'answer_quote': {'type': 'string', 'enum': [''] + units}})
        schema = obj({'coverage': obj({str(i): entry for i in selected})})
        target = dict(instruction=prompts['coverage_instruction'], question=row['question'],
                      answer=row['answer'], allowed_answer_quotes=units,
                      selected_facts=[f for f in facts if f['id'] in selected])
        value = judge.call(prompts['coverage_system'], json.dumps(target, ensure_ascii=False), schema)
        parsed['coverage'] = [dict(fact_id=int(i), **v) for i, v in value['coverage'].items()]
    return dict(**validate_result(row, selected, parsed), selected_ids=selected, selector_key=key)
