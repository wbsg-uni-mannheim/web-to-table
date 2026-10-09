"""
run_p1.py

End-to-end Pipeline 1 (Value-Oriented) runner: reads a JSON input file,
runs the two-stage pipeline per (entity, attribute) cell
(entity_match -> extraction, cross-source reasoning within each cell),
hands the extracted candidates to the Output Layer for fusion + assembly,
and writes the single canonical run trace (JSON + CSV) for evaluation.

All provenance flattening (candidates, prompts, tokens, cost, fused
cells) lives in output_layer.trace + pipelines.p1_value_oriented's own
build_stage_calls()/build_retrieval_meta() adapters -- this script only
orchestrates the steps and supplies run-level metadata (CLI args, git
commit, timestamps) via the shared RunInfo model.

python scripts/run_p1.py `
    --dataset city `
    --input type_i.json `
    --output type_i_results `
    --provider openai `
    --model gpt-6.1-sol
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR      = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_p1")

PIPELINE_LABEL = "p1_value_oriented"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Pipeline 1 (Value-Oriented) end-to-end from a JSON input file."
    )

    p.add_argument("--dataset", required=True,
                   help="Dataset folder name under data/ (e.g. 'city', 'athlete', 'product').")
    p.add_argument("--input",  required=True,
                   help="Input filename under data/<dataset>/input/ (e.g. berlin_type_i.json).")
    p.add_argument("--output", required=True,
                   help="Output filename stem, written as "
                        "data/<dataset>/output/<dataset>_p1_<typei|typeii>/<output>.json "
                        "and .csv. Any extension you pass is stripped.")

    p.add_argument("--task-name", default="p1_value_oriented_run")
    p.add_argument("--notes",     default="")

    p.add_argument("--provider", default="openrouter",
                   choices=["openai", "openrouter"])
    p.add_argument("--model",          default="nvidia/nemotron-3-ultra-550b-a55b:free")
    p.add_argument("--openrouter-key", default=os.environ.get("OPENROUTER_API_KEY", ""))
    p.add_argument("--openai-key",     default=os.environ.get("OPENAI_API_KEY",     ""))
    p.add_argument("--exa-key",        default=os.environ.get("EXA_API_KEY",        ""))

    p.add_argument("--top-k",           type=int,   default=5)
    p.add_argument("--match-threshold", type=float, default=0.6,
                   help="Entity match confidence threshold — 'conflict' sources at or above "
                        "this confidence are dropped (default 0.6).")
    p.add_argument("--no-cache",  action="store_true", help="Disable retriever disk cache.")
    p.add_argument("--cache-dir", default=".retrieval_cache")
    p.add_argument("--prompt-cache-key", default=None,
                   help="OpenAI prompt-cache key, shared across cells in this run "
                        "(ignored for provider=openrouter).")

    return p.parse_args()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    if args.provider == "openai" and not args.prompt_cache_key:
        args.prompt_cache_key = f"{args.dataset}_{PIPELINE_LABEL}"

    # --- Validate API keys ---
    if not args.exa_key:
        logger.error("No Exa API key. Pass --exa-key or set EXA_API_KEY.")
        sys.exit(1)

    if args.provider == "openai":
        api_key = args.openai_key
        env_var = "OPENAI_API_KEY"
    else:  # openrouter
        api_key = args.openrouter_key or os.environ.get("OPENROUTER_API_KEY", "")
        env_var = "OPENROUTER_API_KEY"

    if not api_key:
        logger.error("No %s API key. Set %s.", args.provider, env_var)
        sys.exit(1)

    # --- Validate input file and schema ---
    input_path  = Path("data") / args.dataset / "input" / args.input
    schema_path = Path("data") / args.dataset / "schema.json"

    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)
    if not schema_path.exists():
        logger.error("Schema file not found: %s", schema_path)
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # 1. Load TableSpec
    # ------------------------------------------------------------------ #
    logger.info("=== Step 1: Loading input ===")
    from input_layer.json_loader import from_json_file
    from input_layer.models import InputMode

    spec = from_json_file(input_path, schema_source=schema_path)
    logger.info(
        "TableSpec loaded | title=%r | entity_type=%r | shape=%s | cells_to_fill=%d",
        spec.table_title, spec.entity_type, spec.shape, len(spec.cells_to_fill()),
    )

    mode_tag   = "typeii" if spec.input_mode == InputMode.PARTIAL_TABLE else "typei"
    output_dir = Path("data") / args.dataset / "output" / f"{args.dataset}_p1_{mode_tag}"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.output).stem
    if (output_dir / f"{stem}.json").exists():
        logger.warning("Overwriting existing run: %s", output_dir / f"{stem}.json")

    # ------------------------------------------------------------------ #
    # 2. Web retrieval — Exa, one query per (entity, attribute) cell
    # ------------------------------------------------------------------ #
    started_at = datetime.now(timezone.utc)
    logger.info("=== Step 2: Web retrieval ===")
    from web_retrieval.retriever import ExaRetriever
    from web_retrieval.web_retrieval import retrieve_for_cells

    retriever = ExaRetriever(
        api_key=args.exa_key,
        top_k=args.top_k,
        cache_dir=None if args.no_cache else args.cache_dir,
        entity_type=spec.entity_type,
    )

    retrieval_results = retrieve_for_cells(spec, retriever)

    n_cells_retrieved = sum(len(cells) for cells in retrieval_results.values())
    n_errors = 0
    for entity_name, cells in retrieval_results.items():
        for attr_key, result in cells.items():
            if result.error:
                n_errors += 1
                logger.warning("Retrieval error for %r/%r: %s", entity_name, attr_key, result.error)
            else:
                logger.info(
                    "  %r/%r → %d docs | query=%r | cached=%s | %.0f ms",
                    entity_name, attr_key, len(result.results),
                    result.query, result.cached, result.retrieval_time_ms,
                )
    logger.info("Retrieval complete | %d cells | %d errors", n_cells_retrieved, n_errors)

    # ------------------------------------------------------------------ #
    # 3. Run Pipeline 1 (Value-Oriented) — ends at extracted candidates
    # ------------------------------------------------------------------ #
    logger.info("=== Step 3: Running Pipeline 1 (Value-Oriented) ===")
    logger.info(
        "  provider=%s | model=%s | top_k=%d | match_threshold=%.2f",
        args.provider, args.model, args.top_k, args.match_threshold,
    )
    from pipelines.p1_value_oriented import (
        run_pipeline1_value_oriented,
        candidates_by_entity,
        build_stage_calls,
        build_retrieval_meta,
    )

    records = run_pipeline1_value_oriented(
        spec,
        retriever,
        retrieval_results=retrieval_results,
        llm_provider=args.provider,
        model=args.model,
        match_threshold=args.match_threshold,
        top_k_context=args.top_k,
        prompt_cache_key=args.prompt_cache_key,
    )

    finished_at = datetime.now(timezone.utc)

    for entity_name, cells in records.items():
        for attr_key, record in cells.items():
            if record.error:
                logger.warning("  %r/%r — ERROR: %s", entity_name, attr_key, record.error)
                continue

            n_candidates = (
                len(record.extraction.attributes.get(attr_key, []))
                if record.extraction else 0
            )

            if record.entity_match and not record.entity_match.error:
                n_match   = len(record.entity_match.matching_indices)
                n_sources = len(record.entity_match.source_matches)
                match_str = f"{n_match}/{n_sources} sources matched"
            elif record.entity_match and record.entity_match.error:
                match_str = f"entity_match error: {record.entity_match.error}"
            else:
                match_str = "entity_match skipped"

            logger.info(
                "  %r/%r | candidates=%d | %s | tokens in=%d (cached=%d, write=%d) | cost=$%.6f",
                entity_name, attr_key, n_candidates, match_str,
                record.llm_input_tokens, record.llm_cached_input_tokens, record.llm_cache_write_tokens, record.llm_cost_usd,
            )

    # ------------------------------------------------------------------ #
    # 4. Output Layer — fusion + assembly.
    #
    # Fusion happens exactly once, here — never inside the pipeline. This
    # is the only place candidates get resolved into final values, shared
    # across P1/P2/P3.
    # ------------------------------------------------------------------ #
    logger.info("=== Step 4: Output Layer (fusion + assembly) ===")
    from output_layer import assemble, to_dataframe

    cands = candidates_by_entity(records)

    assembled_table = assemble(
        spec,
        cands,
        pipeline=PIPELINE_LABEL,
    )

    df = to_dataframe(assembled_table, use_display_names=True)
    logger.info("\n=== Filled Table ===\n%s", df.to_string())

    # ------------------------------------------------------------------ #
    # 5. Build + write the run trace (single canonical JSON + CSV).
    #
    # build_stage_calls()/build_retrieval_meta() are P1's own adapters
    # (its runner.py), flattening Dict[entity_name, Dict[attr_key,
    # CellRecord]] into the pipeline-agnostic List[StageCall] /
    # Dict[str, List[RetrievalCallMeta]] the trace needs — everything
    # past that point is pipeline-agnostic.
    # ------------------------------------------------------------------ #
    logger.info("=== Step 5: Writing run trace ===")
    from core.models import RunInfo
    from output_layer import build_run_trace, write_run_trace

    run_info = RunInfo(
        pipeline=PIPELINE_LABEL,
        dataset=spec.entity_type,
        table_title=spec.table_title,
        input_mode=str(spec.input_mode),
        llm_provider=args.provider,
        llm_model=args.model,
        config_hash=_git_commit(),
        started_at=started_at.isoformat(),
        finished_at=finished_at.isoformat(),
        input_file=str(input_path.resolve()),
        output_dir=str(output_dir.resolve()),
        top_k=args.top_k,
        match_threshold=args.match_threshold,
        prompt_cache_key=args.prompt_cache_key,
    )

    calls     = build_stage_calls(records)
    retrieval = build_retrieval_meta(records)

    trace = build_run_trace(
        run_info=run_info,
        spec=spec,
        assembled_table=assembled_table,
        calls=calls,
        retrieval=retrieval,
        candidates_by_entity=cands,
    )
    paths = write_run_trace(trace, assembled_table, output_dir=output_dir, stem=stem)

    # ------------------------------------------------------------------ #
    # 6. Terminal summary — read straight off trace.run_summary, no
    # recomputation here.
    # ------------------------------------------------------------------ #
    s = trace.run_summary
    logger.info(
        "\n=== Run complete ===\n"
        "  task:             %s\n"
        "  pipeline:         %s\n"
        "  model:            %s (%s)\n"
        "  entities:         %d  |  attributes: %d\n"
        "  candidates:       %d (pre-fusion)\n"
        "  filled:           %d / %d cells  (fill rate %.1f%%)\n"
        "  retrieval calls:  %d  |  distinct sources: %d\n"
        "  tokens:           in=%d (cached=%d, write=%d)  out=%d\n"
        "  cost:             $%.6f\n"
        "  duration:         %.1fs\n",
        args.task_name, PIPELINE_LABEL,
        args.model, args.provider,
        s["n_entities"], s["n_attributes"],
        s["total_candidates"],
        s["filled_cells"], s["total_cells"],
        s["fill_rate"] * 100,
        s["n_retrieval_calls"], s["n_distinct_sources"],
        s["total_input_tokens"], s["total_cached_input_tokens"],
        s.get("total_cache_write_tokens", 0), s["total_output_tokens"],
        s["total_cost_usd"],
        s["duration_s"],
    )
    for label, path in paths.items():
        logger.info("  %-10s %s", label + ":", path)


if __name__ == "__main__":
    main()