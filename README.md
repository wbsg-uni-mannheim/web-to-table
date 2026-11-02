# Web-to-Table

Code and benchmark of the Master's thesis *Web-to-Table: RAG Approaches for Automated Data Table Augmentation by Querying the Web*.

Web-to-Table augments entity tables with values found on the live web. It combines retrieval-augmented generation with data integration. Language models match retrieved pages to the intended entity and extract normalised values from the retrieved evidence only. Deterministic fusion then resolves conflicts and keeps every value traceable to its source.

Three pipelines share the same components and differ in how they organise retrieval:

| Pipeline | Retrieval | Searches |
| --- | --- | --- |
| **P1 Value-Oriented** | static, one template query per open cell | one per cell |
| **P2 Record-Oriented** | static, one template query per entity | one per entity |
| **P3 Agent-Oriented** | bounded agentic loop: template entity queries, then model-written queries for attributes still lacking evidence | at most 6 per entity |

On the benchmark of 1,200 cells (smartphones, cities, 2026 Winter Olympic athletes), P3 reached the highest cell accuracy on every dataset across three rounds (89.9% against 85.1% for P1 and 70.4% for P2), with fewer searches and lower cost than P1. See the thesis for the full results and their limits.

## How it works

```
table file + schema file
        │
  Input Layer        validate and normalise into a TableSpec
        │
  Pipeline P1/P2/P3  search (Web Retrieval Module) → entity matching → extraction
        │            ends with candidate values per cell
  Output Layer       fusion → type casting → assembly → run trace
        │
  run files (<stem>.json, .calls.json, .retrieval.json, .turns.json, .csv)
        │
  Evaluation         metrics, stage attribution, case exports → Excel workbook
```

- **Input Layer**: Type I input gives entity names only. Type II input also gives about half of the cells. A JSON `null` marks a confirmed absence, and an omitted key is filled by the pipeline.
- **Web Retrieval Module**: Exa search (`type="auto"`, highlights, top 5) with a disk cache. Every search excludes the domains the ground truth was compiled from. Each result gets a domain reputation score from OpenPageRank.
- **Core**: the shared language-model stages (entity matching, extraction, query generation) and the data contracts.
- **Output Layer**: rule-based fusion with PyDI (voting, median, average, maximum, minimum) plus a local *most recent* resolver. Reputation and recency only break ties.

## Repository layout

```
src/
  input_layer/        load, validate and normalise the input files
  web_retrieval/      query builder, Exa client and cache, reputation scores
  core/               shared models, LLM utilities, matching/extraction/query-generation chains
  pipelines/
    p1_value_oriented/
    p2_record_oriented/
    p3_agent_oriented/
  output_layer/       fusion, casting, assembly, run trace
  evaluation/         metrics, stage attribution, case and P3 analyses
scripts/
  run_p1.py  run_p2.py  run_p3.py     run one pipeline on one input file
  run_evaluation.py                   evaluate runs into one Excel workbook
  rerun_output_layer.py               re-fuse saved runs without new searches or model calls
  data_construction/                  tools used to build the benchmark
data/
  <dataset>/                          city, athlete, product
    schema.json                       attributes: type, unit, description, resolver, difficulty
    ground_truth.json                 reference values and coverage tier per entity
    input/type_i.json, type_ii.json
    output/                           run files
```

## Setup

Requires Python 3.10 or newer.

```bash
git clone <repository-url>
cd <repository>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then fill in your keys
```

API keys (read from `.env` or the environment):

| Variable | Needed for |
| --- | --- |
| `EXA_API_KEY` | web search (required) |
| `OPENAI_API_KEY` | `--provider openai` |
| `OPENROUTER_API_KEY` | `--provider openrouter` |
| `OPR_API_KEY` | OpenPageRank reputation scores (optional; without it, scores stay empty) |
| `LANGCHAIN_API_KEY` | LangSmith tracing for P3 with `--langsmith` (optional) |

## Running a pipeline

Run the scripts from the repository root. Each one loads `data/<dataset>/input/<input>` together with `data/<dataset>/schema.json`, runs the pipeline, and writes the run files to `data/<dataset>/output/<dataset>_p<N>_<typei|typeii>/<output>.*`.

```bash
python scripts/run_p1.py --dataset city --input type_i.json  --output <stem> --provider openai --model gpt-6.1-sol
python scripts/run_p2.py --dataset city --input type_ii.json --output <stem> --provider openai --model gpt-6.1-sol
python scripts/run_p3.py --dataset city --input type_i.json  --output <stem> --provider openai --model gpt-6.1-sol
```

Notes:

- The scripts default to OpenRouter with a free model, which is meant for testing. The benchmark runs used `--provider openai --model gpt-6.1-sol` (and `gpt-5.5` for the round-4 comparison). A model needs a price entry in `src/core/llm.py`, otherwise the run stops at startup.
- `--top-k` (default 5) and `--match-threshold` (default 0.6) are the benchmark settings. P3's budgets are constants in `src/pipelines/p3_agent_oriented/memory.py`.
- Search results are cached in `.retrieval_cache/` and reputation scores in `.reputation_cache/`. Delete the cache (or pass `--no-cache`) to search again.
- `run_info.config_hash` records the current git commit, so commit before an official run.

## Evaluating runs

`run_evaluation.py` expects the run files grouped by round, e.g. `data/<dataset>/output/round1/...`. Move the run folders there after a round is complete. It writes one workbook to `--out-dir`:

```bash
python scripts/run_evaluation.py --data-root data/ --out-dir results/ --suffix _round1 \
    --include-runs /round1/ --stratified --cell-comparison --query-samples -v
```

Evaluate one round (and one model) per call. See the docstring of `scripts/run_evaluation.py` for all options and sheets.

## Building the benchmark inputs

The tools in `scripts/data_construction/` were used to build the datasets:

- `wiki_pageviews.py` measures Wikipedia page views to assign coverage tiers (cities, athletes).
- `type2_masking.py` builds `input/type_ii.json` by stratified masking of the ground truth (half of the cells per coverage tier × difficulty stratum, fixed seed).
- `json_to_xlsx.py` converts a dataset JSON file to Excel for reading by hand.

## Reproducibility

Results are unlikely to reproduce exactly. Search results change over time, language-model outputs vary between runs, and the benchmark rounds were run at specific dates. The run files record every search result, prompt and model output, so fusion and evaluation can be re-run on them without new calls (`rerun_output_layer.py`, `run_evaluation.py`).

## Data sources

The ground truth was compiled from GSMArena, Wikipedia, municipal websites, the IMF and the official 2026 Olympic results, and coverage was measured with Wikipedia page views and GSMArena hit counts. These sources keep their own terms of use.