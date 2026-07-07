"""
run_p2_v2.py

End-to-end Pipeline 2 V2 runner: reads a JSON input file, runs the three-stage
pipeline (extraction → entity_match → fusion), and writes a structured output JSON
with full provenance for evaluation.

Pipeline 2 V2 differs from V1 in three ways:
  - Stage 1 (ExtractionChain)   : extract + semantically normalise candidates in one LLM call
  - Stage 2 (EntityMatchChain)  : filter sources to those describing the target entity
  - Stage 3 (FusionRunner)      : deterministic per-attribute fusion (no LLM call)

The output JSON structure is identical to run_p2.py except:
  - "pipeline" tag in run_info is "p2_v2_staged"
  - records carry "extraction" and "entity_match" stage provenance blocks
  - run_info includes "match_threshold"

Usage
-----
python scripts/run_p2_v2.py \
    --input        data/input/cities_berlin_only.json \
    --output       data/output/cities_berlin_only_p2v2_run1.json \
    --task-name    "cities_berlin_smoke_v2" \
    --task-desc    "Single-entity smoke test: Berlin (Germany), 2 prefilled cells, P2-V2" \
    --dataset      "cities_benchmark_v1" \
    --provider     openrouter \
    --model        openai/gpt-oss-120b:free \
    --top-k        5 \
    --confidence   0.5 \
    --match-threshold 0.6

Environment variables (used as fallback):
    OPENROUTER_API_KEY
    OPENAI_API_KEY
    ANTHROPIC_API_KEY
    TAVILY_API_KEY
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
logger = logging.getLogger("run_p2_v2")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Pipeline 2 V2 (staged) end-to-end from a JSON input file."
    )

    # I/O
    p.add_argument("--input",  required=True, help="Path to input JSON file (Type I or II).")
    p.add_argument("--output", required=True, help="Path to write the output JSON file.")

    # Run metadata
    p.add_argument("--task-name", default="p2_v2_run",
                   help="Short run identifier (e.g. cities_berlin_smoke_v2).")
    p.add_argument("--task-desc", default="",
                   help="One-sentence description of what this run tests.")
    p.add_argument("--dataset",   default="",
                   help="Dataset name / version (e.g. cities_benchmark_v1).")
    p.add_argument("--notes",     default="",
                   help="Free-text notes attached to the output.")

    # Provider / model
    p.add_argument("--provider", default="openrouter",
                   choices=["openai", "anthropic", "openrouter"])
    p.add_argument("--model",          default="openai/gpt-oss-120b:free")
    p.add_argument("--openrouter-key", default=os.environ.get("OPENROUTER_API_KEY", ""))
    p.add_argument("--openai-key",     default=os.environ.get("OPENAI_API_KEY",     ""))
    p.add_argument("--anthropic-key",  default=os.environ.get("ANTHROPIC_API_KEY",  ""))
    p.add_argument("--tavily-key",     default=os.environ.get("TAVILY_API_KEY",     ""))

    # Pipeline config
    p.add_argument("--top-k",           type=int,   default=5)
    p.add_argument("--confidence",      type=float, default=0.5,
                   help="Fusion confidence threshold — cells below this are null (default 0.5).")
    p.add_argument("--match-threshold", type=float, default=0.6,
                   help="Entity match confidence threshold — sources below this are dropped (default 0.6).")
    p.add_argument("--search-depth",    default="advanced", choices=["basic", "advanced"])
    p.add_argument("--no-cache",        action="store_true", help="Disable Tavily disk cache.")
    p.add_argument("--cache-dir",       default=".retrieval_cache")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Git helper (identical to run_p2.py)
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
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
    started_at: datetime,
    finished_at: datetime,
) -> dict:
    """
    Assemble the full output dict written to JSON.

    Structure (identical to run_p2.py except where noted):
    {
      "run_info"    : metadata — includes match_threshold (V2-only)
      "run_summary" : aggregate metrics
      "input_layer" : serialised TableSpec
      "retrieval"   : per-entity Tavily results
      "records"     : per-entity EntityRecord with V2 stage provenance:
                        entity_match — Stage 1 prompt, per-source match decisions
                        extraction   — Stage 2 prompt, candidates, token counts
                        fused_cells  — Stage 3 final values with candidates + null_reason
    }
    """
    duration_s   = (finished_at - started_at).total_seconds()
    total_filled = sum(
        sum(1 for c in r.fused_cells.values() if not c.is_null)
        for r in records.values()
    )
    total_cells = sum(len(r.fused_cells) for r in records.values())
    fill_rate   = (total_filled / total_cells) if total_cells > 0 else 0.0
    total_in    = sum(r.llm_input_tokens  for r in records.values())
    total_out   = sum(r.llm_output_tokens for r in records.values())
    total_cost  = sum(r.llm_cost_usd      for r in records.values())

    return {
        # ── run metadata ──────────────────────────────────────────────────
        "run_info": {
            "task_name":            args.task_name,
            "task_desc":            args.task_desc,
            "dataset":              args.dataset,
            "notes":                args.notes,
            "pipeline":             "p2_v2_staged",          # V2 tag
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
            "match_threshold":      args.match_threshold,    # V2-only
            "search_depth":         args.search_depth,
        },

        # ── aggregate metrics ─────────────────────────────────────────────
        "run_summary": {
            "n_entities":          spec.n_entities,
            "n_attributes":        spec.n_attributes,
            "filled_cells":        total_filled,
            "null_cells":          total_cells - total_filled,
            "fill_rate":           round(fill_rate, 4),
            "total_input_tokens":  total_in,
            "total_output_tokens": total_out,
            "total_cost_usd":      round(total_cost, 6),
        },

        # ── input layer ───────────────────────────────────────────────────
        "input_layer": spec.model_dump(),

        # ── web retrieval ─────────────────────────────────────────────────
        # Identical to V1: raw Tavily results stored before pipeline runs so
        # retrieval evidence is always available even if a stage fails.
        "retrieval": {
            entity_name: result.model_dump()
            for entity_name, result in retrieval_results.items()
        },

        # ── pipeline 2 V2 records ─────────────────────────────────────────
        # Each EntityRecord carries full stage provenance:
        #   entity_match.prompt         — exact Stage 1 prompt sent to LLM
        #   entity_match.source_matches — per-source match decisions + rationale
        #   entity_match.llm_*          — Stage 1 token counts and cost
        #   extraction.prompt           — exact Stage 2 prompt sent to LLM
        #                                 (context already filtered to matched sources)
        #   extraction.attributes       — per-attribute candidate lists (normalised)
        #   extraction.llm_*            — Stage 2 token counts and cost
        #   fused_cells                 — per-attribute FusedCell with:
        #                                   candidates, confidence, rationale,
        #                                   winning_source_url, null_reason
        #                                 null_reason values:
        #                                   "not_in_sources"  — retrieval coverage gap
        #                                   "low_confidence"  — fusion below threshold
        #                                   "no_consensus"    — sources conflict
        #   retrieval_context           — full context injected into Stage 1 prompt
        #   llm_input_tokens            — aggregate across all LLM stages
        #   llm_cost_usd                — aggregate across all LLM stages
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
    if not args.tavily_key:
        logger.error("No Tavily API key. Pass --tavily-key or set TAVILY_API_KEY.")
        sys.exit(1)

    if args.provider == "openai":
        api_key = args.openai_key
        env_var = "OPENAI_API_KEY"
    elif args.provider == "anthropic":
        api_key = args.anthropic_key
        env_var = "ANTHROPIC_API_KEY"
    else:  # openrouter
        api_key = args.openrouter_key or os.environ.get("OPENROUTER_API_KEY", "")
        env_var = "OPENROUTER_API_KEY"

    if not api_key:
        logger.error("No %s API key. Set %s.", args.provider, env_var)
        sys.exit(1)

    # --- Validate input file ---
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    # --- Build the dated run folder: {dataset}_p2v2_{DDMMYYYY} ---
    run_date = datetime.now(timezone.utc).strftime("%d%m%Y")
    run_dir_name = f"{args.dataset}_p2v2_{run_date}"
    output_dir = Path(args.output).parent / run_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # keep the original filename the user asked for, just inside the new folder
    output_path = output_dir / Path(args.output).name

    # ------------------------------------------------------------------ #
    # 1. Load TableSpec
    # ------------------------------------------------------------------ #
    logger.info("=== Step 1: Loading input ===")
    from input_layer.json_loader import from_json_file

    spec = from_json_file(input_path)
    logger.info(
        "TableSpec loaded | title=%r | entity_type=%r | shape=%s | cells_to_fill=%d",
        spec.table_title, spec.entity_type, spec.shape, len(spec.cells_to_fill()),
    )

    # ------------------------------------------------------------------ #
    # 2. Web retrieval (shared with P2-V1 — same retriever, same cache)
    # ------------------------------------------------------------------ #
    logger.info("=== Step 2: Web retrieval ===")
    from web_retrieval import TavilyRetriever, retrieve_for_entities

    retriever = TavilyRetriever(
        api_key=args.tavily_key,
        top_k=args.top_k,
        search_depth=args.search_depth,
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
    # 3. Run Pipeline 2 V2
    # ------------------------------------------------------------------ #
    logger.info("=== Step 3: Running Pipeline 2 V2 ===")
    logger.info(
        "  provider=%s | model=%s | top_k=%d | confidence=%.2f | match_threshold=%.2f",
        args.provider, args.model, args.top_k, args.confidence, args.match_threshold,
    )
    from pipelines.p2_v2 import run_pipeline2_v2

    started_at = datetime.now(timezone.utc)

    records = run_pipeline2_v2(
        spec,
        retriever,
        retrieval_results=retrieval_results,
        llm_provider=args.provider,
        model=args.model,
        confidence_threshold=args.confidence,
        match_threshold=args.match_threshold,
        top_k_context=args.top_k,
    )

    finished_at = datetime.now(timezone.utc)

    # Log per-entity stage summary
    for entity_name, record in records.items():
        if record.error:
            logger.warning("  %r — ERROR: %s", entity_name, record.error)
            continue

        n_filled = sum(1 for c in record.fused_cells.values() if not c.is_null)
        n_total  = len(record.fused_cells)

        # Stage 1 match summary
        if record.entity_match and not record.entity_match.error:
            n_match   = len(record.entity_match.matching_indices)
            n_sources = len(record.entity_match.source_matches)
            match_str = f"{n_match}/{n_sources} sources matched"
        elif record.entity_match and record.entity_match.error:
            match_str = f"entity_match error: {record.entity_match.error}"
        else:
            match_str = "entity_match skipped"

        logger.info(
            "  %r | filled=%d/%d | %s | cost=$%.6f",
            entity_name, n_filled, n_total, match_str, record.llm_cost_usd,
        )

    # ------------------------------------------------------------------ #
    # 4. Assemble and write run JSON (full provenance)
    # ------------------------------------------------------------------ #
    logger.info("=== Step 4: Writing run JSON ===")
    output = _build_output(
        args, spec, retrieval_results, records, started_at, finished_at
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Run JSON written → %s", output_path)

    # ------------------------------------------------------------------ #
    # 5. Output Layer — assemble, fuse (PyDI), write table outputs
    # ------------------------------------------------------------------ #
    logger.info("=== Step 5: Output Layer ===")
    from output_layer import assemble, run_pydi_fusion, write_all, to_dataframe, records_to_table

    PIPELINE_LABEL = "p2_v2_staged"

    assembled_table = assemble(spec, records, pipeline=PIPELINE_LABEL)

    value_dict = records_to_table(records, spec)
    fused_df   = run_pydi_fusion({PIPELINE_LABEL: value_dict}, spec)

    logger.info("PyDI fused table:\n%s", fused_df.to_string())

    stem        = f"{Path(args.input).stem}_p2v2"
    table_paths = write_all(
        assembled_table,
        output_dir=output_path.parent,
        stem=stem,
    )

    df = to_dataframe(assembled_table, use_display_names=True)
    logger.info("\n=== Filled Table ===\n%s", df.to_string())

    # ------------------------------------------------------------------ #
    # Files written to disk
    # ------------------------------------------------------------------ #
    #   data/output/<task_name>.json              ← full provenance run JSON
    #   data/output/<stem>_table.json             ← clean value table (JSON)
    #   data/output/<stem>_table.csv              ← clean value table (CSV)
    #   data/output/<stem>_provenance.json        ← per-cell provenance
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # 6. Terminal summary
    # ------------------------------------------------------------------ #
    s = output["run_summary"]
    logger.info(
        "\n=== Run complete ===\n"
        "  task:             %s\n"
        "  pipeline:         p2_v2_staged\n"
        "  model:            %s (%s)\n"
        "  entities:         %d  |  attributes: %d\n"
        "  filled:           %d / %d cells  (fill rate %.1f%%)\n"
        "  tokens:           in=%d  out=%d\n"
        "  cost:             $%.6f\n"
        "  duration:         %.1fs\n"
        "  output:           %s",
        args.task_name,
        args.model, args.provider,
        s["n_entities"], s["n_attributes"],
        s["filled_cells"], s["filled_cells"] + s["null_cells"],
        s["fill_rate"] * 100,
        s["total_input_tokens"], s["total_output_tokens"],
        s["total_cost_usd"],
        output["run_info"]["duration_s"],
        output_path,
    )


if __name__ == "__main__":
    main()