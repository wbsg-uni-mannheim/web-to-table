"""
run_p1.py

End-to-end Pipeline 1 runner: reads a JSON input file, runs the cell-level
pipeline (retrieve -> extract+entity-check -> fuse, per cell), and writes a
structured output JSON with full provenance for evaluation.

Mirrors scripts/run_p2_v2.py's CLI shape exactly, minus the
--match-threshold flag (P1 has no separate entity-matching stage — see
pipelines/p1/extraction.py's docstring for why the entity check is folded
into the single per-cell extraction call instead).

python scripts/run_p1.py `
    --dataset city `
    --input berlin_type_i.json `
    --output berlin_results.json `
    --provider openrouter `
    --model nvidia/nemotron-3-ultra-550b-a55b:free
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
logger = logging.getLogger("run_p1")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Pipeline 1 (cell-level, value-oriented) end-to-end from a JSON input file."
    )

    p.add_argument("--dataset", required=True,
                   help="Dataset folder name under data/ (e.g. 'city', 'athlete', 'product').")
    p.add_argument("--input",  required=True,
                   help="Input filename under data/<dataset>/input/ (e.g. berlin_type_i.json).")
    p.add_argument("--output", required=True,
                   help="Output filename, written under data/<dataset>/output/<dataset>_p1_<date>/.")

    p.add_argument("--task-name", default="p1_run")
    p.add_argument("--task-desc", default="")
    p.add_argument("--notes",     default="")

    p.add_argument("--provider", default="openrouter",
                   choices=["openai", "anthropic", "openrouter"])
    p.add_argument("--model",          default="openai/gpt-oss-120b:free")
    p.add_argument("--openrouter-key", default=os.environ.get("OPENROUTER_API_KEY", ""))
    p.add_argument("--openai-key",     default=os.environ.get("OPENAI_API_KEY",     ""))
    p.add_argument("--anthropic-key",  default=os.environ.get("ANTHROPIC_API_KEY",  ""))
    p.add_argument("--exa-key",        default=os.environ.get("EXA_API_KEY",        ""))

    p.add_argument("--top-k",      type=int,   default=5)
    p.add_argument("--confidence", type=float, default=0.5,
                   help="Fusion confidence threshold — cells below this are null (default 0.5).")
    p.add_argument("--no-cache",  action="store_true", help="Disable retriever disk cache.")
    p.add_argument("--cache-dir", default=".retrieval_cache")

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
    started_at: datetime,
    finished_at: datetime,
) -> dict:
    duration_s   = (finished_at - started_at).total_seconds()
    total_filled = sum(
        sum(1 for c in r.fused_cells.values() if c is not None and not c.is_null)
        for r in records.values()
    )
    total_cells = sum(len(r.fused_cells) for r in records.values())
    fill_rate   = (total_filled / total_cells) if total_cells > 0 else 0.0
    total_in    = sum(r.llm_input_tokens  for r in records.values())
    total_out   = sum(r.llm_output_tokens for r in records.values())
    total_cost  = sum(r.llm_cost_usd      for r in records.values())

    return {
        "run_info": {
            "task_name":            args.task_name,
            "task_desc":            args.task_desc,
            "dataset":              args.dataset,
            "notes":                args.notes,
            "pipeline":             "p1_cell_level",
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
        },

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

        "input_layer": spec.model_dump(),

        "retrieval": {
            f"{entity_name}::{attr_key}": result.model_dump()
            for (entity_name, attr_key), result in retrieval_results.items()
        },

        # Each EntityRecord carries full per-cell provenance under `cells`:
        #   cells[attr_key].extraction.candidates / prompt / llm_*
        #   fused_cells[attr_key] — resolved FusedCell (candidates, confidence,
        #                           resolver, fusion_reason, winning_source_url)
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
    elif args.provider == "anthropic":
        api_key = args.anthropic_key
        env_var = "ANTHROPIC_API_KEY"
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
    run_dir_name = f"{args.dataset}_p1_{run_date}"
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
    # 2. Web retrieval — Exa, per (entity, attribute) cell
    # ------------------------------------------------------------------ #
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

    n_errors = sum(1 for r in retrieval_results.values() if r.error)
    logger.info(
        "Retrieved %d cells (%d with errors)", len(retrieval_results), n_errors,
    )

    # ------------------------------------------------------------------ #
    # 3. Run Pipeline 1
    # ------------------------------------------------------------------ #
    logger.info("=== Step 3: Running Pipeline 1 ===")
    logger.info(
        "  provider=%s | model=%s | top_k=%d | confidence=%.2f",
        args.provider, args.model, args.top_k, args.confidence,
    )
    from pipelines.p1 import run_pipeline1

    started_at = datetime.now(timezone.utc)

    records = run_pipeline1(
        spec,
        retriever,
        retrieval_results=retrieval_results,
        llm_provider=args.provider,
        model=args.model,
        confidence_threshold=args.confidence,
        top_k_context=args.top_k,
    )

    finished_at = datetime.now(timezone.utc)

    for entity_name, record in records.items():
        n_filled = sum(1 for c in record.fused_cells.values() if c is not None and not c.is_null)
        n_total  = len(record.fused_cells)
        status   = f"ERROR: {record.error}" if record.error else "ok"
        logger.info(
            "  %r | filled=%d/%d | %s | cost=$%.6f",
            entity_name, n_filled, n_total, status, record.llm_cost_usd,
        )

    # ------------------------------------------------------------------ #
    # 4. Assemble and write run JSON (full provenance)
    # ------------------------------------------------------------------ #
    logger.info("=== Step 4: Writing run JSON ===")
    output = _build_output(args, spec, retrieval_results, records, started_at, finished_at)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Run JSON written → %s", output_path)

    # ------------------------------------------------------------------ #
    # 5. Output Layer — assemble + write table outputs.
    #
    # NOTE (mirrors run_p2_v2.py's Step 5 note): fusion already happened
    # once, per cell, inside pipelines/p1/fusion.py's resolve_cell(). No
    # second fusion pass is run here.
    # ------------------------------------------------------------------ #
    logger.info("=== Step 5: Output Layer ===")
    from output_layer import assemble, write_all, to_dataframe

    PIPELINE_LABEL = "p1_cell_level"
    assembled_table = assemble(spec, records, pipeline=PIPELINE_LABEL)

    stem        = f"{Path(args.input).stem}_p1"
    table_paths = write_all(assembled_table, output_dir=output_path.parent, stem=stem)

    df = to_dataframe(assembled_table, use_display_names=True)
    logger.info("\n=== Filled Table ===\n%s", df.to_string())

    # ------------------------------------------------------------------ #
    # 6. Terminal summary
    # ------------------------------------------------------------------ #
    s = output["run_summary"]
    logger.info(
        "\n=== Run complete ===\n"
        "  task:             %s\n"
        "  pipeline:         p1_cell_level\n"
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
