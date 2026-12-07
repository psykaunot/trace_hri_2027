# ViFailback evaluation

Gemma answered one task-completion question for each of 110 recorded manipulation episodes. Its input contained the task, numeric summaries of the robot's joint states and visual observations. Gemma had described the camera sequence in blocks. For the reported run, it described the last image of each episode. Earlier observations remained in the input. Gemma received no dataset outcome annotations when answering.

Qwen evaluated the answers against facts derived from the dataset's task, outcome and failure annotations. FA and RC use the TRACE offline evaluator. IC uses the archived semantic-v4 prompt and the references selected for each question in the original run. Each selected reference counts once. A reference is covered when the judge identifies its content in a literal quote from the answer.

## Quick Start

Run all commands from the repository root. To average the archived scores, use Python 3.10 or later:

```bash
python3 -m vifailback.run summarize
```

| Metric | Mean | Available answers |
|---|---:|---:|
| Factual accuracy (FA) | 81.4% | 110/110 |
| Information completeness (IC) | 47.0% | 110/110 |
| Response compatibility (RC) | 100.0% | 110/110 |

## Generate answers with Gemma

The input for each episode is frozen at the answer-generation stage. You can run this step without downloading the videos or recreating the image descriptions. The client uses `jsonschema`. The evaluation step also requires `transformers` and the Qwen tokenizer. Install client dependencies in your Python environment:

```bash
python3 -m pip install 'jsonschema>=4.23,<5' 'transformers>=4.51,<5'
```

Start the model server in a separate terminal with a compatible GPU and vLLM (the original run used 0.19.1). Obtain access to the Gemma checkpoint on Hugging Face before starting the server.

```bash
vllm serve google/gemma-4-E4B-it \
  --revision 83df0a889143b1dbfc61b591bbc639540fd9ce4c \
  --served-model-name trace-gemma4-e4b --port 8000 \
  --max-model-len 40960 --max-num-seqs 1 --enforce-eager \
  --reasoning-parser gemma4 --mm-processor-cache-gb 0 \
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'
```

```bash
python3 -m vifailback.run generate --url http://127.0.0.1:8000 --out /tmp/trace-vifailback/answers
```

## Evaluate answers with Qwen

You can stop Gemma after generating the answers and use the same GPU for Qwen. Start Qwen in a separate terminal:

```bash
vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --served-model-name qwen3:8b --port 8001 \
  --max-model-len 40960 --max-num-seqs 1 --enforce-eager \
  --reasoning-parser qwen3 \
  --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}' \
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'
```

```bash
python3 -m vifailback.run evaluate --url http://127.0.0.1:8001 \
  --tokenizer Qwen/Qwen3-8B --answers /tmp/trace-vifailback/answers \
  --out /tmp/trace-vifailback/scores
python3 -m vifailback.run summarize --scores /tmp/trace-vifailback/scores
```

Omit `--answers` to evaluate the archived Gemma answers directly. Use a separate output directory for each run. Add `--episode 0` to either model command to try one episode. Running the same command again skips completed episodes. The summary checks that the directory contains results for all 110 episodes.

Fresh inference can produce different answers or judgments. The runner retries incomplete or invalid judgments, retaining valid decisions. The semantic-coverage retry uses the archived sampling settings and a larger output budget on the last attempt.

## Files

- `episodes.jsonl.gz` contains the exact inputs used to generate answers, dataset episode IDs, final-frame hashes, archived answers and evaluation facts. Only the task, question and flat memory are sent to Gemma.
- `final_frame_descriptions.json` contains the 110 written descriptions, keyed by zero-based experiment episode number. The same text is already embedded in each frozen generation input.
- `protocol.json` contains the Gemma request template and semantic coverage prompt. The FA and RC prompts are shared with `offline_evaluation/prompts.json`.
- `episode_scores.csv` records the archived scores for each dataset episode. Dataset revision: `21df46c2585c52e5a62df5f4b946bae6cbc6fed7`.
