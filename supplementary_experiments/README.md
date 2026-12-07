# Visual memory comparisons

Gemma answered the same 160 questions in four conditions. It saw either the last archived image or an ordered sequence of selected images, each with and without the robot's stored flat-memory context. Qwen evaluated the 640 answers against the episode records. The real-robot evaluation has a separate [ViFailback directory](../vifailback/README.md).

## Quick Start

Run the commands below from the repository root with Python 3.10 or later. Install NumPy and jsonschema in the client environment. Extract the user-study dataset linked in the [main README](../README.md) and set these paths:

```bash
export TRACE_DATA=/path/to/user_study_data
export VISUAL_RUN=/tmp/trace-visual
python3 -m supplementary_experiments.run --help
```

The runner reads the study questions, task records, images and evaluation references from that dataset. It rebuilds the memory context and checks its hash for every question. The frozen protocol supplies the published selection of 934 frame occurrences across 32 episodes.

## Generate and evaluate

Start a vLLM server with the checkpoint and settings below. You may run the two models successively on the same GPU. The machine needs sufficient memory for multimodal inference with the stated context size.

```bash
vllm serve google/gemma-4-E4B-it \
  --revision 83df0a889143b1dbfc61b591bbc639540fd9ce4c \
  --served-model-name trace-gemma4-e4b --port 8000 --reasoning-parser gemma4 \
  --max-model-len 65536 --max-num-seqs 1 --enforce-eager \
  --limit-mm-per-prompt '{"image":124,"audio":0,"video":0}'
```

```bash
for view in scene history; do
  python3 -m supplementary_experiments.run generate --view "$view" \
    --data "$TRACE_DATA" --url http://127.0.0.1:8000 --out "$VISUAL_RUN/answers"
done
```

```bash
vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --served-model-name qwen3:8b --port 8001 --reasoning-parser qwen3 \
  --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}' \
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}' \
  --max-model-len 32768 --max-num-seqs 1 --enforce-eager
```

```bash
for view in scene history; do
  python3 -m supplementary_experiments.run evaluate --view "$view" \
    --data "$TRACE_DATA" --url http://127.0.0.1:8001 \
    --answers "$VISUAL_RUN/answers" --out "$VISUAL_RUN/scores"
done
python3 -m supplementary_experiments.run summarize \
  --data "$TRACE_DATA" --scores "$VISUAL_RUN/scores" > "$VISUAL_RUN/summary.json"
```

For a single question, add `--case 'TRACE-000|2|1'` to both model commands and use a separate output directory. The full summary requires both views and all 160 questions. It uses complete pairs separately for each metric and reports participant-cluster intervals and task-pair sensitivities. New inference can produce different answers or scores.

## Frame selection

To repeat the adjacent-image comparisons with Gemma, run:

```bash
python3 -m supplementary_experiments.run select --data "$TRACE_DATA" \
  --url http://127.0.0.1:8000 --out "$VISUAL_RUN/selection.json"
```

Pass `--selection "$VISUAL_RUN/selection.json"` to the history generation command to use that selection. By default, generation uses the archived frame IDs and hashes in `protocol.json`.
