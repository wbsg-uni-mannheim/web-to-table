"""
run_p2.py

End-to-end Pipeline 2 (Record-Oriented) runner: reads a JSON input file,
runs the two-stage pipeline (entity_match → extraction), hands the
extracted candidates to the Output Layer for fusion + assembly, and
writes a structured output JSON with full provenance for evaluation.

python scripts/run_p2.py `
    --dataset city `
    --input berlin_type_i.json `
    --output berlin_results.json `
    --provider openrouter `
    --model nvidia/nemotron-nano-9b-v2:free

python scripts/run_p2.py `
    --dataset city `
    --input subset_type_i.json `
    --output subset_type_i_results.json `
    --provider openrouter `
    --model nvidia/nemotron-nano-9b-v2:free
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR      = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_p2")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Pipeline 2 (Record-Oriented) end-to-end from a JSON input file."
    )

    p.add_argument("--dataset", required=True,
                   help="Dataset folder name under data/ (e.g. 'city', 'athlete', 'product').")
    p.add_argument("--input",  required=True,
                   help="Input filename under data/<dataset>/input/ (e.g. berlin_type_i.json).")
    p.add_argument("--output", required=True,
                   help="Output filename, written under data/<dataset>/output/<dataset>_p2ro_<date>/.")

    p.add_argument("--task-name", default="p2_record_oriented_run")
    p.add_argument("--task-desc", default="")
    p.add_argument("--notes",     default="")

    p.add_argument("--provider", default="openrouter",
                   choices=["openai", "openrouter"])
    p.add_argument("--model",          default="openai/gpt-oss-120b:free")
    p.add_argument("--openrouter-key", default=os.environ.get("OPENROUTER_API_KEY", ""))
    p.add_argument("--openai-key",     default=os.environ.get("OPENAI_API_KEY",     ""))
    p.add_argument("--exa-key",        default=os.environ.get("EXA_API_KEY",        ""))

    p.add_argument("--top-k",           type=int,   default=5)
    p.add_argument("--confidence",      type=float, default=0.5,
                   help="Output Layer fusion confidence threshold — cells below this "
                        "are null (default 0.5). Applied at assembly time, not inside "
                        "the pipeline.")
    p.add_argument("--match-threshold", type=float, default=0.6,
                   help="Entity match confidence threshold — 'conflict' sources at or above "
                        "this confidence are dropped (default 0.6).")
    p.add_argument("--no-cache",  action="store_true", help="Disable retriever disk cache.")
    p.add_argument("--cache-dir", default=".retrieval_cache")
    p.add_argument("--prompt-cache-key", default=None,
                   help="OpenAI prompt-cache key, shared across entities in this run "
                        "(ignored for provider=openrouter).")

    return p.parse_args()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Output builder
# ---------------------------------------------------------------------------

def _build_output(
    args: argparse.Namespace,
    spec,
    retrieval_results: dict,
    records: dict,
    assembled_table,
    started_at: datetime,
    finished_at: datetime,
) -> dict:
    duration_s = (finished_at - started_at).total_seconds()

    # Candidate counts (pre-fusion) — a record's extraction stage may have
    # produced zero, one, or many candidates per attribute; this is
    # informational, not a fill rate. Fill rate is only meaningful after
    # fusion, which happens in the Output Layer (see assembled_table below).
    total_candidates = sum(
        len(c)
        for r in records.values() if r.extraction
        for c in r.extraction.attributes.values()
    )
    total_in   = sum(r.llm_input_tokens  for r in records.values())
    total_out  = sum(r.llm_output_tokens for r in records.values())
    total_cost = sum(r.llm_cost_usd      for r in records.values())

    return {
        "run_info": {
            "task_name":            args.task_name,
            "task_desc":            args.task_desc,
            "dataset":              args.dataset,
            "notes":                args.notes,
            "pipeline":             "p2_record_oriented",
            "provider":             args.provider,
            "model":                args.model,
            "input_file":           str(Path(args.input).resolve()),
            "output_file":          str(Path(args.output).resolve()),
            "git_commit":           _git_commit(),
            "started_at":           started_at.isoformat(),
            "finished_at":          finished_at.isoformat(),
            "duration_s":           round(duration_s, 3),
            "top_k":                args.top_k,
            "confidence_threshold": args.confidence,
            "match_threshold":      args.match_threshold,
        },

        "run_summary": {
            "n_entities":           spec.n_entities,
            "n_attributes":         spec.n_attributes,
            "total_candidates":     total_candidates,
            "filled_cells":         sum(
                1 for row in assembled_table.rows
                for key in assembled_table.attribute_keys
                if not row.cells.get(key).is_null
            ),
            "total_cells":          assembled_table.n_rows * assembled_table.n_cols,
            "fill_rate":            round(assembled_table.fill_rate(), 4),
            "total_input_tokens":   total_in,
            "total_output_tokens":  total_out,
            "total_cost_usd":       round(total_cost, 6),
        },

        "input_layer": spec.model_dump(),

        "retrieval": {
            entity_name: result.model_dump()
            for entity_name, result in retrieval_results.items()
        },

        # Each EntityRecord carries stage provenance only (no fused_cells —
        # fusion happens in the Output Layer):
        #   entity_match.prompt / source_matches / llm_*
        #   extraction.prompt / attributes (candidates) / llm_*
        "records": {
            name: record.model_dump()
            for name, record in records.items()
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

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

    run_date     = datetime.now(timezone.utc).strftime("%d%m%Y")
    run_dir_name = f"{args.dataset}_p2ro_{run_date}"
    output_dir   = Path("data") / args.dataset / "output" / run_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / args.output

    # ------------------------------------------------------------------ #
    # 1. Load TableSpec
    # ------------------------------------------------------------------ #
    logger.info("=== Step 1: Loading input ===")
    from input_layer.json_loader import from_json_file

    spec = from_json_file(input_path, schema_source=schema_path)
    logger.info(
        "TableSpec loaded | title=%r | entity_type=%r | shape=%s | cells_to_fill=%d",
        spec.table_title, spec.entity_type, spec.shape, len(spec.cells_to_fill()),
    )

    # ------------------------------------------------------------------ #
    # 2. Web retrieval — Exa (matches runner.py's ExaRetriever contract)
    # ------------------------------------------------------------------ #
    logger.info("=== Step 2: Web retrieval ===")
    from web_retrieval.retriever import ExaRetriever
    from web_retrieval.web_retrieval import retrieve_for_entities

    retriever = ExaRetriever(
        api_key=args.exa_key,
        top_k=args.top_k,
        cache_dir=None if args.no_cache else args.cache_dir,
        entity_type=spec.entity_type,
    )

    retrieval_results = retrieve_for_entities(spec, retriever)

    for entity_name, result in retrieval_results.items():
        if result.error:
            logger.warning("Retrieval error for %r: %s", entity_name, result.error)
        else:
            logger.info(
                "  %r → %d docs | query=%r | cached=%s | %.0f ms",
                entity_name, len(result.results),
                result.query, result.cached, result.retrieval_time_ms,
            )

    # ------------------------------------------------------------------ #
    # 3. Run Pipeline 2 (Record-Oriented) — ends at extracted candidates
    # ------------------------------------------------------------------ #
    logger.info("=== Step 3: Running Pipeline 2 (Record-Oriented) ===")
    logger.info(
        "  provider=%s | model=%s | top_k=%d | match_threshold=%.2f",
        args.provider, args.model, args.top_k, args.match_threshold,
    )
    from pipelines.p2_record_oriented import (
        run_pipeline2_record_oriented,
        candidates_by_entity,
    )

    started_at = datetime.now(timezone.utc)

    records = run_pipeline2_record_oriented(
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

    for entity_name, record in records.items():
        if record.error:
            logger.warning("  %r — ERROR: %s", entity_name, record.error)
            continue

        n_candidates = sum(len(v) for v in record.extraction.attributes.values()) if record.extraction else 0

        if record.entity_match and not record.entity_match.error:
            n_match   = len(record.entity_match.matching_indices)
            n_sources = len(record.entity_match.source_matches)
            match_str = f"{n_match}/{n_sources} sources matched"
        elif record.entity_match and record.entity_match.error:
            match_str = f"entity_match error: {record.entity_match.error}"
        else:
            match_str = "entity_match skipped"

        logger.info(
            "  %r | candidates=%d | %s | cost=$%.6f",
            entity_name, n_candidates, match_str, record.llm_cost_usd,
        )

    # ------------------------------------------------------------------ #
    # 4. Output Layer — fusion + assembly.
    #
    # Fusion happens exactly once, here — never inside the pipeline. This
    # is the only place candidates get resolved into final values, shared
    # across P1/P2/P3.
    # ------------------------------------------------------------------ #
    logger.info("=== Step 4: Output Layer (fusion + assembly) ===")
    from output_layer import assemble, write_all, to_dataframe

    PIPELINE_LABEL = "p2_record_oriented"
    assembled_table = assemble(
        spec,
        candidates_by_entity(records),
        pipeline=PIPELINE_LABEL,
        confidence_threshold=args.confidence,
    )

    stem        = f"{Path(args.input).stem}_p2ro"
    table_paths = write_all(assembled_table, output_dir=output_path.parent, stem=stem)

    df = to_dataframe(assembled_table, use_display_names=True)
    logger.info("\n=== Filled Table ===\n%s", df.to_string())

    # ------------------------------------------------------------------ #
    # 5. Write run JSON (full provenance)
    # ------------------------------------------------------------------ #
    logger.info("=== Step 5: Writing run JSON ===")
    output = _build_output(args, spec, retrieval_results, records, assembled_table, started_at, finished_at)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Run JSON written → %s", output_path)

    # ------------------------------------------------------------------ #
    # 6. Terminal summary
    # ------------------------------------------------------------------ #
    s = output["run_summary"]
    logger.info(
        "\n=== Run complete ===\n"
        "  task:             %s\n"
        "  pipeline:         p2_record_oriented\n"
        "  model:            %s (%s)\n"
        "  entities:         %d  |  attributes: %d\n"
        "  candidates:       %d (pre-fusion)\n"
        "  filled:           %d / %d cells  (fill rate %.1f%%)\n"
        "  tokens:           in=%d  out=%d\n"
        "  cost:             $%.6f\n"
        "  duration:         %.1fs\n"
        "  output:           %s",
        args.task_name,
        args.model, args.provider,
        s["n_entities"], s["n_attributes"],
        s["total_candidates"],
        s["filled_cells"], s["total_cells"],
        s["fill_rate"] * 100,
        s["total_input_tokens"], s["total_output_tokens"],
        s["total_cost_usd"],
        output["run_info"]["duration_s"],
        output_path,
    )


if __name__ == "__main__":
    main()