# TRACE: Linking Robot Explanations to Execution Evidence and Human Judgments

**TRACE** stands for **T**race-grounded **R**obot **A**ction and **C**hoice **E**xplanations.

**User-study data:** [Download from Google Drive](https://drive.google.com/drive/folders/11tdx4gz1otNGA1CnoO0GW7cwnGpKycp9?usp=sharing).
The dataset (approximately 4 GB) is distributed separately to keep the Git repository small.

**Real-robot evaluation:** We tested TRACE on 110 recorded manipulation episodes from the [ViFailback dataset](https://huggingface.co/datasets/sii-rhos-ai/ViFailback-Dataset). The [ViFailback experiment](vifailback/README.md) includes the frozen inputs, per-episode scores and commands to generate and evaluate answers.

This repository is configured to run experiments through one entrypoint:

`./main.sh`

It executes household tasks in AI2-THOR, records execution evidence in flat memory,
and answers five predefined questions per task. The `none` condition provides
scripted answers reporting the task goal and outcome and declining detailed explanations.

## Quick Start

After installing the dependencies and starting a model service (see below):

```bash
export LLM_BACKEND=vllm
export VLLM_BASE_URL=http://127.0.0.1:8000
export ARM_AGENT=1
./main.sh \
  --task "Task 10" \
  --model qwen3:8b \
  --prompting-method react \
  --extraction-method llm \
  --memory-method flat \
  --output-dir experiment_outputs/task10_flat_react \
  --headless
```

## Linux Installation

Use Python 3.12 with a working NVIDIA driver and Vulkan support for AI2-THOR
CloudRendering. Run commands from the repository root:

```bash
conda env create -f environment.yml
conda activate ai2thor_env
python verify_release.py --runtime
```

To update an existing environment:

```bash
conda env update -f environment.yml --prune
```

The environment includes Python, Tk, FFmpeg and the dependencies from
`requirements.txt`. The model service is configured separately (see Models Setup).

Alternatively, use a Python virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python verify_release.py --runtime
```

With the virtual-environment option, the graphical participant interface also
requires system Tk (`python3-tk` on Debian/Ubuntu). Initial execution downloads the AI2-THOR simulator and the
`sentence-transformers/all-MiniLM-L6-v2` action-matching model.

Optional backends and speech dependencies are listed in `requirements-optional.txt`.
Install the packages needed for your chosen features. Audio also requires system
support and uses `mpg123` when available.

## Common Options

- `--task "Task N"` select a task (1–16; a number alone is also accepted).
- `--model "<MODEL_NAME>"` choose the model or served model identifier.
- `--prompting-method react|cot|baseline` choose the prompting technique.
- `--extraction-method llm` choose the extraction method for evaluation.
- `--memory-method flat|none` choose flat memory or scripted control.
- `--output-dir <PATH>` set the required output directory; use a fresh directory for each run.
- `--headless` skip the participant GUI and run the predefined questions automatically.
- `--audio` enable microphone and speech in the graphical Q&A interface.
- `--no-qa` execute simulation and memory creation only.
- `--resume <OUTPUT_DIR>` resume Q&A from a saved run without simulating again.
- `--live-logs` accepted; execution logs already stream to the terminal.
- `--response-mode standard|status` accepted for compatibility; both retain standard Q&A behavior.

Select the backend using `LLM_BACKEND=vllm|ollama|gemini` (default: `vllm`).
Set `ARM_AGENT=1` to enable the arm and use the same agent mode when comparing runs.
Remove `--headless` for the graphical participant interface.

Path note:

- Run commands from the repository root.
- Set `PYTHON=/path/to/python` to select the interpreter used by `main.sh`.
- `.env.example` documents environment variables; it is not loaded automatically.

## Models Setup

The model service may run on another machine. Simulation still requires working
AI2-THOR rendering on the machine running the experiment.

### vLLM

Start an OpenAI-compatible vLLM server in a separate environment. The client
requirements do not install or launch vLLM. Configure the server to serve your
chosen model as `qwen3:8b` and expose `/v1/chat/completions`, then set:

```bash
export LLM_BACKEND=vllm
export VLLM_BASE_URL=http://127.0.0.1:8000
export SERVED_MODEL_NAME_REASONING=qwen3:8b
export SERVED_MODEL_NAME_SUMMARISER=qwen3:8b
export SERVED_MODEL_NAME_EVALUATOR=qwen3:8b
export VLLM_THINK=false
```

Run the command in Quick Start. `VLLM_API_KEY` is optional for authenticated servers.
Separate endpoints can be supplied through `VLLM_BASE_URL_REASONING`,
`VLLM_BASE_URL_SUMMARISER`, and `VLLM_BASE_URL_EVALUATOR`.

### Ollama

Install the optional `ollama` Python package and start an Ollama service:

```bash
ollama pull qwen3:8b
export LLM_BACKEND=ollama
export OLLAMA_HOST=http://localhost:11434
./main.sh \
  --task "Task 10" \
  --model qwen3:8b \
  --prompting-method react \
  --extraction-method llm \
  --memory-method flat \
  --output-dir experiment_outputs/task10_ollama \
  --headless
```

### Gemini

Install the optional `langchain-google-genai` package. Set `GOOGLE_API_KEY` in your
shell and replace `<GEMINI_MODEL>` with an available model identifier:

```bash
export LLM_BACKEND=gemini
./main.sh \
  --task "Task 10" \
  --model "<GEMINI_MODEL>" \
  --prompting-method react \
  --extraction-method llm \
  --memory-method flat \
  --output-dir experiment_outputs/task10_gemini \
  --headless
```

`GEMINI_MODEL`, when set, overrides `--model` for this backend. Gemini sends prompts
to its provider; optional speech output also uses an external service.

## Available Tasks


Task split:

- `Task 1` to `Task 8`: failure scenarios
- `Task 9` to `Task 16`: success scenarios

- `Task 1` - make coffee (goal: a clean mug is filled with coffee and on top of the countertop)
- `Task 2` - boil water (goal: a pot is filled with water, on top of a stove burner that is turned on)
- `Task 3` - heat potato (goal: a potato is on a plate and inside a microwave that is turned on)
- `Task 4` - heat potato (goal: a potato is on a plate and inside a microwave that is turned on)
- `Task 5` - boil water (goal: a pot is filled with water, on top of a stove burner that is turned on)
- `Task 6` - make coffee (goal: a clean mug is filled with coffee and on top of the countertop)
- `Task 7` - boil water (goal: a pot is filled with water, on top of a stove burner that is turned on)
- `Task 8` - toast bread (goal: bread slice is inside the toaster and toaster is turned on)
- `Task 9` - clean plate (goal: a clean plate is on top of the countertop)
- `Task 10` - store apple in fridge (goal: an apple is inside the closed fridge)
- `Task 11` - prepare tomato slice (goal: a sliced tomato is on top of a plate)
- `Task 12` - chill wine bottle (goal: a wine bottle is inside the closed fridge)
- `Task 13` - heat soup (goal: a heated bowl of soup is on top of the countertop)
- `Task 14` - organize cup in cabinet (goal: a cup is inside a closed cabinet)
- `Task 15` - serve lettuce (goal: sliced lettuce is on top of a plate)
- `Task 16` - warm pan on stove (goal: a pan is on top of a stove burner that is turned on)

Repeated-task differences:

- `Task 1` vs `Task 6` (`make coffee`)
  - `Task 1`: failure setup `occupied`
  - `Task 6`: failure setup `drop`
- `Task 3` vs `Task 4` (`heat potato`)
  - `Task 3`: no explicit chosen failure
  - `Task 4`: failure setup `occupied_put`
- `Task 2` vs `Task 5` vs `Task 7` (`boil water`)
  - `Task 2`: no explicit chosen failure
  - `Task 5`: failure setup `ambiguous_plan`
  - `Task 7`: failure setup `wrong_perception`

## Outputs

Each run writes to the directory supplied through `--output-dir`:

- `plans.txt`: execution plan log.
- `flat_summaries/step_N_flat_summary.json`: flat execution memory, when enabled.
- `object_metadata/`: simulator object snapshots.
- `ego_img/` and `video/`: simulator images and video.
- `evaluation_results/session_summary_*.json`: questions, answers, evaluations and timing.
- `experiment_config.json`: run configuration.

Resume questions from an existing run:

```bash
./main.sh --resume experiment_outputs/task10_flat_react --headless
```

Resume uses the saved flat records and configuration and generates new answers.

## Evaluation

The simulator entrypoint retains its original runtime evaluator. The paper's
160-answer evaluation is a separate pass over frozen answers, implemented in
`offline_evaluation/`. It does not regenerate answers or change participant data.

The supplied prompts are the source-typed prompts used for the reported evaluation:
answer-independent reference selection, sentence judgments, a same-model verification
pass, and coverage assessment. FA is 1/(1 + contradicted sentences), available only
if a sentence is supported or contradicted. IC counts covered selected fact IDs once;
RC indicates question engagement. No global score or separate temporal score is formed.
No human annotations, adjudication overrides or private analysis scripts are included.

### Inputs

Use a frozen, anonymized JSONL inventory (optionally gzip), one row per answer:
`key`, `question`, `answer`, and `facts`. Each fact has integer `id`, `kind`, original
`text`, and a nonempty `sources` list. Supported kinds are `execution_record`,
`prescribed_plan`, `task_specification`, `recorded_outcome`, `stored_memory`, and
`reconstructed_context`. Optional `answer_id` is preserved.

The paper inventory includes every field from every flat-memory snapshot, executed
actions, the earliest recorded plan, goal/outcome records, and explicitly marked
current-code context reconstruction. Identical field values retain all source
occurrences. Reconstruction is not an archived historical prompt. The earlier
session-summary fact list alone is insufficient to recreate this inventory.
`prepare_manifest` validates and freezes an already constructed inventory; it does
not reconstruct or certify source completeness. The private study manifest is not
bundled here, and the raw run download alone is not a ready-made evaluation manifest.

```bash
python -m offline_evaluation.prepare_manifest \
  --input complete_typed_inventory.jsonl.gz --out frozen_manifest.jsonl.gz
python -m offline_evaluation.evaluate \
  --manifest frozen_manifest.jsonl.gz --tokenizer /path/to/Qwen3-8B \
  --url http://127.0.0.1:8000 --out evaluation.jsonl
```

Serve non-quantized `Qwen/Qwen3-8B` as `qwen3:8b` with structured JSON output support;
the reported checkpoint revision is `b968826d9c46dd6066d109eabc6255188de91218`.
The tokenizer must already be available locally. Client dependencies include
`transformers` and `jsonschema`. Requests use temperature 0, top_p 0.9, thinking
disabled, a 40,960-token context budget, and 4,096 output tokens. Inputs are never
silently truncated. Coverage output is partitioned into batches of eight IDs while
retaining all selected facts and the complete answer in each request.

Retry only failed rows with unchanged evidence and prompts:

```bash
python -m offline_evaluation.evaluate \
  --manifest frozen_manifest.jsonl.gz --tokenizer /path/to/Qwen3-8B \
  --url http://127.0.0.1:8000 --retry-from evaluation.jsonl --out retry.jsonl
```

Retries reuse completed calls and partition unfinished sentence output while keeping
the complete answer and fact inventory. The retry output budget is 8,192 tokens.
Mechanical normalization (such as duplicate selected IDs) is recorded. Errors remain
explicit rows without invented scores. Outputs are exclusively created, never overwritten.
Original and retry rows remain separate; a completed retry supersedes the failed row
with the same key. Changing serving software or hardware can change model judgments.

The `react` generation configuration uses application-controlled retrieval from flat
records. Scripted-control answers are not part of this automatic evaluation.

## User-Study Data

Use the Google Drive link at the top of this README to download the dataset.
It contains 32 participants (16 flat, 16 scripted control), 64 sessions,
questionnaire answers, 30 linked comments and simulator artifacts. Participant
IDs run from TRACE-000 to TRACE-031; no identity crosswalk is included.

Place the downloaded files under `user_study_data/` at the repository root,
with `validate.py`, `MANIFEST.json` and `runs/` directly inside that directory.
See the downloaded `DATA_DESCRIPTION.md` for file descriptions and analysis conventions.
Validate the downloaded dataset with:

```bash
python user_study_data/validate.py --checksums
```

## Verification

```bash
python verify_release.py
python verify_release.py --runtime
./main.sh --help
```

These checks validate release structure, syntax and optional runtime imports.
The Q&A and evaluation flows have also been checked with controlled model responses.
A complete simulator-plus-model run has not been validated on the preparation
machine because its NVIDIA driver was unavailable.

## References


This work builds on ideas from:

```
@article{liu2023reflect,
    title={REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction},
    author={Liu, Zeyi and Bahety, Arpit and Song, Shuran},
    journal={arXiv preprint arXiv:2306.15724},
    year={2023}
}

@inproceedings{Joublin_2024,
    title={CoPAL: Corrective Planning of Robot Actions with Large Language Models},
    url={http://dx.doi.org/10.1109/ICRA57147.2024.10610434},
    DOI={10.1109/icra57147.2024.10610434},
    booktitle={2024 IEEE International Conference on Robotics and Automation (ICRA)},
    publisher={IEEE},
    author={Joublin, Frank and Ceravola, Antonello and Smirnov, Pavel and Ocker, Felix and
            Deigmoeller, Joerg and Belardinelli, Anna and Wang, Chao and Hasler, Stephan and
            Tanneberg, Daniel and Gienger, Michael},
    year={2024},
    month=may,
    pages={8664--8670}
}
```

## Citation

If you use TRACE in your research, please cite our HRI 2027 paper.

> Yanis Diallo, Pradip Pramanick, Frank Joublin, Antonello Ceravola, Silvia Rossi, and Alessandro Sperduti. 2027. TRACE: Linking Robot Explanations to Execution Evidence and Human Judgments. In *Proceedings of the 2027 ACM/IEEE International Conference on Human-Robot Interaction (HRI ’27)*. https://doi.org/10.1145/3833868.3874439

```bibtex
@inproceedings{diallo2027trace,
  author    = {Diallo, Yanis and Pramanick, Pradip and Joublin, Frank and
               Ceravola, Antonello and Rossi, Silvia and Sperduti, Alessandro},
  title     = {{TRACE}: Linking Robot Explanations to Execution Evidence and Human Judgments},
  booktitle = {Proceedings of the 2027 ACM/IEEE International Conference on Human-Robot Interaction},
  year      = {2027},
  doi       = {10.1145/3833868.3874439}
}
```
