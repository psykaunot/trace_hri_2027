"""Generate and score ViFailback task-completion answers from frozen inputs."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
from statistics import mean
import tempfile
from urllib.request import Request, urlopen

from offline_evaluation import evaluate as paper

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_once(path, record):
    """Make only complete episode files visible, including on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as temp:
        try:
            json.dump(record, temp, ensure_ascii=False)
            temp.write("\n")
            temp.close()
            os.link(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def episodes():
    with gzip.open(HERE / "episodes.jsonl.gz", "rt", encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if [row["episode"] for row in rows] != list(range(110)):
        raise ValueError("Expected the 110 archived episodes in order")
    return rows


def completion(url, payload):
    import jsonschema

    request = Request(url.rstrip("/") + "/v1/chat/completions",
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=900) as response:
        choice = json.load(response)["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"Incomplete response: {choice['finish_reason']}")
    value = json.loads(choice["message"]["content"])
    jsonschema.validate(value, payload["response_format"]["json_schema"]["schema"])
    return value


def generate(url, case, protocol):
    template = protocol["generation"]
    message = {"role": "user", "content": json.dumps(case["generation"])}
    payload = dict(template, messages=[*template["messages"], message])
    return completion(url, payload)["answer"]


def coverage_decision(url, question, answer, reference, system, tokenizer, settings):
    units = paper.answer_units(answer)
    schema = {"anyOf": [paper.obj({
        "reason": {"type": "string"},
        "relation": {"type": "string", "enum": [relation]},
        "answer_quote": {"type": "string", "enum": units if relation == "expressed" else [""]},
    }) for relation in ("expressed", "opposite", "unknown", "omitted")]}
    user = json.dumps(dict(question=question, answer=answer, reference=reference))
    messages = [dict(role="system", content=system), dict(role="user", content=user)]
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=True, return_dict=False)
    budget, temperature, top_p = settings
    if len(tokens) + budget > 40960:
        raise ValueError("Semantic IC request exceeds the model context")
    payload = dict(model="qwen3:8b", messages=messages, temperature=temperature, top_p=top_p,
                   max_tokens=budget, stream=False, chat_template_kwargs={"enable_thinking": True},
                   response_format={"type": "json_schema", "json_schema": {
                       "name": "coverage_relation", "strict": True, "schema": schema}})
    return completion(url, payload)


def evaluate(url, case, answer, protocol, prompts, tokenizer):
    import jsonschema

    question = case["generation"]["question"]
    row = dict(question=question, answer=answer, facts=case["facts"])
    judge = paper.CheckedJudge(url, tokenizer, 40960)
    coverage_settings = [(16384, 0., .9), (16384, .6, .95), (32768, .6, .95)]
    try:
        result = paper.evaluate(row, prompts, judge, {})
    except (ValueError, jsonschema.ValidationError):
        retry = paper.RetryJudge(url, tokenizer, 40960, judge.calls)
        retry.output_tokens = 8192
        result = paper.evaluate(row, prompts, retry, {})
        coverage_settings = coverage_settings[1:]
    decisions = []
    references = case["coverage_references"]
    for settings in coverage_settings:
        try:
            for ref in references[len(decisions):]:
                decision = coverage_decision(url, question, answer, ref, protocol["coverage_system"],
                                             tokenizer, settings)
                decisions.append(dict(fact_id=ref["id"], **decision))
            break
        except (ValueError, jsonschema.ValidationError):
            if settings == coverage_settings[-1]:
                raise
    ic = mean(d["relation"] == "expressed" for d in decisions)
    return dict(FA=result["FA_evidence"], IC=ic, RC=result["RC_evidence"],
                judgments=result["judgments"], coverage=decisions)


def episode_file(directory, case):
    return directory / f"episode_{case['episode']:03d}.json"


def summarize(rows, cases):
    expected = {(c["episode"], c["dataset_episode"]) for c in cases}
    observed = {(int(r["episode"]), r["dataset_episode"]) for r in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError("Incomplete, duplicated or mismatched episode identifiers")
    for metric in ("FA", "IC", "RC"):
        values = [float(r[metric]) for r in rows if r[metric] not in ("", None)]
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid {metric} score")
        average = f"{mean(values):.1%}" if values else "unavailable"
        print(f"{metric}: {average} ({len(values)}/{len(rows)} answers)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summarize", help="Average archived or newly computed scores")
    summary.add_argument("--scores", type=Path, help="Directory produced by evaluate")
    for name in ("generate", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--url", required=True, help="Model server base URL")
        cmd.add_argument("--out", required=True, type=Path)
        cmd.add_argument("--episode", type=int, choices=range(110), metavar="0..109")
        if name == "evaluate":
            cmd.add_argument("--answers", type=Path, help="Use generated answers instead of archived answers")
            cmd.add_argument("--tokenizer", required=True, help="Qwen tokenizer name or local path")
    args = parser.parse_args()
    cases = episodes()
    if args.command == "summarize":
        if args.scores:
            rows = [read(episode_file(args.scores, case)) for case in cases]
        else:
            with (HERE / "episode_scores.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
        return summarize(rows, cases)

    protocol = read(HERE / "protocol.json")
    if args.command == "evaluate":
        from transformers import AutoTokenizer
        revision = "b968826d9c46dd6066d109eabc6255188de91218" if args.tokenizer == "Qwen/Qwen3-8B" else None
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=revision)
        prompts = read(HERE.parent / "offline_evaluation/prompts.json")
    for case in cases:
        if args.episode is not None and case["episode"] != args.episode:
            continue
        path = episode_file(args.out, case)
        record = dict(episode=case["episode"], dataset_episode=case["dataset_episode"])
        if args.command == "evaluate":
            answer = case["archived_answer"]
            if args.answers:
                generated = read(episode_file(args.answers, case))
                if any(generated[k] != v for k, v in record.items()):
                    raise ValueError(f"Generated answer belongs to a different episode: {path.name}")
                answer = generated["answer"]
            record["answer"] = answer
        if path.exists():
            saved = read(path)
            required = ("FA", "IC", "RC") if args.command == "evaluate" else ("answer",)
            if any(saved.get(k) != v for k, v in record.items()) or any(k not in saved for k in required):
                raise ValueError(f"Incompatible existing output: {path}")
            continue
        if args.command == "generate":
            record["answer"] = generate(args.url, case, protocol)
        else:
            record.update(evaluate(args.url.rstrip("/"), case, answer, protocol, prompts, tokenizer))
        write_once(path, record)
        print(path, flush=True)


if __name__ == "__main__":
    main()
