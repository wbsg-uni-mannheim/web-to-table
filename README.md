# Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion

This repository provides the code and evaluation data accompanying the paper [Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion](https://arxiv.org/abs/2612.03623).

## Abstract

> Tables that describe entities by their attributes are a common way to collect and compare information, but the values needed to fill such tables are often spread over web pages that differ in format, recency and reliability. Retrieval-augmented generation (RAG) can fill table cells from the live web and link every value to the evidence that supports it, yet it is unclear how retrieval for this task is best organised. We compare three RAG pipelines within Web-to-Table, an evaluation framework in which all pipelines share entity matching, evidence-only extraction and deterministic data fusion, and differ mainly in their retrieval strategy. The value-wise pipeline searches once per cell, the record-wise pipeline once per entity, and the adaptive RAG pipeline performs additional searches, with queries written by the language model, wherever evidence remains insufficient. On W2T-Bench, a new benchmark of 1,200 cells on products, cities and athletes with multi-hop attributes and the reference sources excluded, the adaptive RAG pipeline was the most accurate on every dataset across three rounds. It reached 89.9% cell accuracy against 85.1% and 70.4%, while issuing 41% fewer searches and incurring approximately 26% lower cost than the value-wise pipeline. All pipelines achieved approximately 95% precision on filled cells, so they differed mainly in how many cells they could fill.
>
> **Keywords:** table completion, retrieval-augmented generation, adaptive RAG, table augmentation, benchmark

The abstract and all counts in this README follow the paper.

## What is Web-to-Table?

Web-to-Table addresses **web-based table completion**. The input is a schema, in which every attribute has a type, a unit or format and a one-sentence description, and a list of entity names, possibly with some cells already known. Every open cell should receive the value that holds for the entity, using only evidence retrieved from the live web, together with the sources, dates and rationale behind it. A cell without evidence stays empty.

Every pipeline runs the same sequence of steps and differs only in how it organises the search:

```
schema + entities ──► search ──► entity matching ──► extraction ──► fusion ──► completed table + run trace
                      (Exa,      (LLM, drops pages   (LLM,          (rules,
                      cached)    about other         evidence       PyDI)
                                 entities)           only)
```

| Pipeline | Retrieval | Searches |
| --- | --- | --- |
| **P1 value-wise** | static: one template query per open cell | one per open cell |
| **P2 record-wise** | static: one template query per entity | one per entity|
| **P3 adaptive RAG** | starts like P2, then adds targeted searches, with queries written by the model, for attributes whose evidence is still insufficient. Rules decide when to search and when to stop | at most 6 per entity|

The repository provides:

- **W2T-Bench**: three datasets (products, cities, athletes) with 50 entities and 8 attributes each, 1,200 cells in total. Entities are stratified by web coverage (head, mid, tail) and attributes by difficulty (easy, medium, hard), with multi-hop attributes, namesakes, time-sensitive facts and cells without a true value.
- **The framework**: input validation, cached web retrieval, the three pipelines, rule-based fusion and a run trace that connects every filled value to its evidence.
- **The evaluation**: metrics computed by code from the run files (no LLM judge), stage attribution of failing cells and exports for manual analysis.

## Results

Round 1, unfilled tables, mean over the three datasets (from the paper). Cost includes model calls and searches at list price.

| Metric | P1 value-wise | P2 record-wise | P3 adaptive RAG |
| --- | ---: | ---: | ---: |
| Cell accuracy (%) | 85.1 | 70.4 | **89.9** |
| Output density (%) | 87.9 | 71.7 | **92.1** |
| Fully-correct rate (%) | 36.0 | 7.3 | **56.0** |
| Searches per dataset | 400 | **50** | 235 |
| Cost per filled cell (US cents) | 2.24 | **0.57** | 1.59 |

The adaptive RAG pipeline had the highest cell accuracy, output density and fully-correct rate on every dataset in all three rounds. See the paper for the results on partially filled tables, the stratified analysis and the error analysis.

## The W2T-Bench benchmark

| | Product | City | Athlete |
| --- | --- | --- | --- |
| Entities from | GSMArena | Wikipedia | Olympic results |
| Head / mid / tail | ≥ 2.5M / ≥ 100k / < 100k hits | ≥ 100k / ≥ 50k / < 50k views | ≥ 30k / ≥ 2k / < 2k views |
| Ground truth | GSMArena, Wikipedia | Wikipedia, municipal sites, IMF, World Population Review | Olympic results, Wikipedia |
| Excluded domains | `gsmarena.com` | `imf.org`, `worldpopulationreview.com` | `olympics.com` |
| Main challenge | units, identifier granularity, predecessors | namesakes, city proper vs. metro area, changing facts | results after model cut-offs, changing nationality |

Every search also excludes `wikipedia.org`, `wikidata.org` and `wikimedia.org`, so values have to be found on and integrated from secondary pages.

Each dataset has 20 head, 20 mid and 10 tail entities, and three easy, three medium and two hard attributes. Hard attributes are comparisons or bridge comparisons that need facts about a second entity, such as a phone's predecessor or the host nation of the Games.

**Files per dataset** (`data/<dataset>/`):

| File | Content |
| --- | --- |
| `schema.json` | `{"schema": [...]}`, one entry per attribute with `name`, `attr_type` (numerical, categorical, temporal, boolean), `unit`, `description`, `fusion_resolver` and `difficulty` |
| `ground_truth.json` | `{entity_name: {attr_key: value, ..., "coverage": "head"}}`. A value is a single accepted value, a list of accepted alternatives or `null` (no true value exists) |
| `input/unfilled.json` | the entity names only |
| `input/partially_filled.json` | the entity names with half of the cells given, masked at random within each coverage × difficulty stratum (fixed seed) |

In an input file, a JSON `null` marks a confirmed absence, and an omitted key is a cell the pipeline has to fill.

## Repository structure

| Path | Purpose |
| --- | --- |
| `src/input_layer/` | load, validate and normalise the input files into a `TableSpec` |
| `src/web_retrieval/` | template queries, Exa client and cache, domain exclusion, Open PageRank reputation |
| `src/core/` | data contracts and the shared LLM stages: entity matching, extraction (cell and record templates), query generation |
| `src/pipelines/p1_value_wise/`, `p2_record_wise/`, `p3_adaptive_rag/` | the three pipelines (P3: working memory, rule-based control, LangGraph loop) |
| `src/output_layer/` | fusion, type casting, table assembly and the run trace |
| `src/evaluation/` | metrics, stage attribution, case exports and P3 analyses |
| `scripts/run_p1.py`, `run_p2.py`, `run_p3.py` | run one pipeline on one input file |
| `scripts/run_evaluation.py` | evaluate a round of runs into one Excel workbook |
| `scripts/rerun_output_layer.py` | re-fuse saved runs without new searches or model calls |
| `scripts/data_construction/` | tools used to build W2T-Bench |
| `notebooks/results_analysis.ipynb` | numbers, tables and figures from the evaluation workbooks |
| `data/<dataset>/` | schema, ground truth, input files and run files of each dataset |

Each run writes five files, named after its output stem:

| File | Content |
| --- | --- |
| `<stem>.json` | run settings, run summary, input table and one report per cell (value, candidates, resolver, winning source) |
| `<stem>.calls.json` | every model call with its full prompt |
| `<stem>.retrieval.json` | every search with the full content of its sources |
| `<stem>.turns.json` | the turns of P3 (P3 only) |
| `<stem>.csv` | the completed table, values only |

## Getting started

### Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/wbsg-uni-mannheim/web-to-table.git
cd web-to-table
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
| `OPR_API_KEY` | Open PageRank reputation scores (optional, without it the scores stay empty) |

### Running a pipeline

Run the scripts from the repository root. Each one loads `data/<dataset>/input/<input>` together with `data/<dataset>/schema.json` and writes the run files to `data/<dataset>/output/<dataset>_p<N>_<unfilled|partial>/<output>.*`.

```bash
python scripts/run_p1.py --dataset city --input unfilled.json         --output <stem> --provider openai --model gpt-6.1-sol
python scripts/run_p2.py --dataset city --input partially_filled.json --output <stem> --provider openai --model gpt-6.1-sol
python scripts/run_p3.py --dataset city --input unfilled.json         --output <stem> --provider openai --model gpt-6.1-sol
```

- The scripts default to OpenRouter with a free model, which is meant for testing only. The benchmark runs used `--provider openai --model gpt-6.1-sol`. A model needs a price entry in `src/core/llm.py`, otherwise the run stops at startup.
- `--top-k` (default 5) and `--match-threshold` (default 0.6) are the benchmark settings. P3's budgets (6 searches per entity, 2 entity-level and 2 cell-level queries per attribute) are constants in `src/pipelines/p3_adaptive_rag/memory.py`.
- Search results are cached in `.retrieval_cache/` and reputation scores in `.reputation_cache/`. Delete the cache (or pass `--no-cache`) to search again.
- `run_info.config_hash` records the current git commit, so commit before an official run.

### Evaluating runs

`run_evaluation.py` expects the run files grouped by round, e.g. `data/<dataset>/output/round1/...`. Move the run folders there once a round is complete. It writes one workbook to `--out-dir`:

```bash
python scripts/run_evaluation.py --data-root data/ --out-dir results/ --suffix _round1 \
    --include-runs /round1/ --stratified --cell-comparison --query-samples -v
```

Evaluate one round (and one model) per call. The docstring of `scripts/run_evaluation.py` lists all options and sheets.

## Data sources and license

The code is released under the Apache License 2.0. The ground truth was compiled from GSMArena, Wikipedia, municipal websites, the IMF, World Population Review and the official 2026 Olympic results, and coverage was measured with Wikipedia page views and GSMArena hit counts. These sources keep their own terms of use.

## Citation

If you use the code, prompts, or the W2T-Bench benchmark, please cite the paper:

```bibtex
@misc{vubizer2026webtotable,
  title         = {Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion},
  author        = {Vu, Thu-Huong and Bizer, Christian},
  year          = {2026},
  eprint        = {2612.03623},
  archiveprefix = {arXiv},
  primaryclass  = {cs.CL}
}
```
