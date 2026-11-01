# Which Crowd Answers Should an LLM Aggregator Read?

Code for selecting crowd answers before abstractive aggregation. The experiments use CrowdWSA and E2E, Human, LLM, and Hybrid crowds, and Qwen-32B and DeepSeek-Flash aggregators.

## Methods

| Method | Operation |
| --- | --- |
| ALL | Aggregate every answer. |
| RANDOM | Aggregate a uniform random subset, averaged over three seeds. |
| NEAR-1 | Aggregate the answer closest to the semantic center. |
| EXTRACT | Return that central answer directly. |
| MEAN | Exactly minimize squared error between the subset mean and the full mean. |
| DIST | Exactly minimize Gaussian-kernel MMD between the subset and the full crowd. |
| COVER | Exactly minimize the mean squared distance to the nearest selected answer. |
| NEAR | Keep the answers closest to the semantic center. |

The subset size is `ceil(r * K)` for retention levels 25%, 50%, and 75%. Selected answers retain their original order. The aggregator sees numbered answers only. E5 embeddings use the `query: ` prefix, attention-mask mean pooling, unit normalization, and a 512-token limit. DIST uses the median within-instance pair distance pooled separately for each crowd.

RANDOM uses the seeds and per-instance seed schedule in `configs/`. Local generation settings are specified in `configs/paper.json`, with separate context lengths for each dataset and for source generation.

## Installation

Use Python 3.10 or later with a CUDA environment for local inference.

```bash
pip install -r requirements.txt
```

Phi-3-small source generation uses a separate environment with `requirements-phi.txt` and `VLLM_USE_V1=0`.

For E2E evaluation, obtain the author implementations of [e2e-cleaning](https://github.com/tuetschek/e2e-cleaning) and [TGen](https://github.com/UFAL-DSG/tgen). Pass their root directories to the evaluator. COMET uses `Unbabel/wmt22-comet-da` with the revision in `configs/paper.json`.

## Prepare answer pools

Obtain the original [CrowdWSA](https://aclanthology.org/D19-5904/) TSV files and the original [E2E test set](https://github.com/tuetschek/e2e-dataset). CrowdWSA keeps the first nonempty response for each worker and sentence. E2E groups the original test rows by meaning representation, samples 300 groups with 6–19 answers using seed 42, and preserves repeated answer texts.

```bash
python run.py prepare --dataset CrowdWSA --raw data/raw/crowdwsa --output data/crowdwsa
python run.py prepare --dataset E2E --raw data/raw/testset_w_refs.csv --output data/e2e
```

Each preparation writes `candidates.jsonl`, `instances.jsonl`, and `gold.jsonl`. A candidate record has the following structure:

```json
{"id": "item-id", "crowd": "Human", "candidates": [{"text": "First answer"}, {"text": "Second answer"}]}
```

The instance file contains `id` and `input`. The gold file contains `id`, `src`, and `reference` for CrowdWSA, or `id` and `mr` for E2E. Gold records are used by evaluation.

The nine source models and their task prompts are specified in `configs/paper.json`. Source answers use one file per model, with `id` and `answer` fields. To generate a source file:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py sources --dataset E2E \
  --instances data/e2e/instances.jsonl --model Qwen2.5-7B-Instruct \
  --output answers/e2e/Qwen2.5-7B-Instruct.jsonl
```

Models can be loaded from a local directory with `--model-path`. Source precision follows the per-task configuration and can be specified with `--dtype`. Reuse the collected source-answer files when comparing selection methods on fixed candidates. Construct all three crowds after preparing the nine files:

```bash
python run.py combine --human data/e2e/candidates.jsonl \
  --answers answers/e2e --output data/e2e/all_crowds.jsonl
```

LLM pools follow the model order in the configuration. Hybrid pools contain the Human answers followed by all nine LLM answers.

## Embed, select, and aggregate

The commands below use E2E. Use `CrowdWSA` and the corresponding paths for translation.

```bash
python run.py embed --candidates data/e2e/all_crowds.jsonl --output cache/e2e
python run.py select --dataset E2E --candidates data/e2e/all_crowds.jsonl \
  --embeddings cache/e2e --output outputs/e2e/selections.jsonl

CUDA_VISIBLE_DEVICES=0,1 python run.py aggregate --dataset E2E \
  --candidates data/e2e/all_crowds.jsonl --selections outputs/e2e/selections.jsonl \
  --backend QWEN --output outputs/e2e/qwen.jsonl

python run.py aggregate --dataset E2E \
  --candidates data/e2e/all_crowds.jsonl --selections outputs/e2e/selections.jsonl \
  --backend DEEPSEEK --output outputs/e2e/deepseek.jsonl
```

Set `DEEPSEEK_API_KEY` in the environment before API inference. DeepSeek-Flash runs with thinking disabled. Both aggregators use temperature zero and output limits of 128 tokens for CrowdWSA and 1,024 for E2E. Identical aggregation prompts share a generation result. Generation files support resuming completed requests.

## Evaluate and report

CrowdWSA uses mean sentence COMET multiplied by 100. E2E uses mean instance SER, `100 * (added + missing + wrong value) / target slots`, with the author evaluator. RANDOM averages its seeds within each instance before dataset averaging. Prompt cost uses the Qwen tokenizer and excludes the fixed instruction.

```bash
python run.py evaluate --dataset E2E --candidates data/e2e/all_crowds.jsonl \
  --gold data/e2e/gold.jsonl --selections outputs/e2e/selections.jsonl \
  --generations outputs/e2e/qwen.jsonl --backend QWEN \
  --cleaning-root vendor/e2e-cleaning --tgen-root vendor/tgen \
  --output outputs/e2e/qwen_scores.jsonl

python run.py evaluate --dataset E2E --candidates data/e2e/all_crowds.jsonl \
  --gold data/e2e/gold.jsonl --selections outputs/e2e/selections.jsonl \
  --generations outputs/e2e/deepseek.jsonl --backend DEEPSEEK \
  --cleaning-root vendor/e2e-cleaning --tgen-root vendor/tgen \
  --output outputs/e2e/deepseek_scores.jsonl

python run.py report --evaluations outputs/e2e/qwen_scores.jsonl \
  outputs/e2e/deepseek_scores.jsonl --output outputs/e2e/report
```

For CrowdWSA, use the same evaluation command with `--dataset CrowdWSA`. `--comet-checkpoint` accepts a local official COMET checkpoint. Reports include CSV summaries and LaTeX rows for output quality and selected-answer quality.

After producing reports for both datasets, generate the retention figure:

```bash
python run.py plot --crowdwsa outputs/crowdwsa/report/summary.jsonl \
  --e2e outputs/e2e/report/summary.jsonl --output outputs/retention.pdf
```

The `cases` command exports candidate texts, selections, and aggregated answers for specified instance IDs:

```bash
python run.py cases --candidates data/e2e/all_crowds.jsonl \
  --selections outputs/e2e/selections.jsonl --generations outputs/e2e/qwen.jsonl \
  --ids item-id --output outputs/e2e/cases.jsonl
```
