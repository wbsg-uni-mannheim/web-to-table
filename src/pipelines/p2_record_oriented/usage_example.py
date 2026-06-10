"""
smoke_test_p2.py

Minimal smoke test for Pipeline 2 — one entity, two attributes, cheapest
OpenAI model. Designed to verify the full chain runs end-to-end without
spending more than a few cents.

Run:
    OPENAI_API_KEY=sk-...  python smoke_test_p2.py
    TAVILY_API_KEY=tvly-... python smoke_test_p2.py

Or with explicit keys:
    python smoke_test_p2.py --openai-key sk-... --tavily-key tvly-...

What it checks:
  - TableSpec + Entity build correctly
  - TavilyRetriever fetches at least one document
  - P2Chain calls the LLM and returns a valid _LLMResponse via structured output
  - _map_to_fused_cells produces FusedCell objects (filled or null, both are fine)
  - Token counts are non-zero
  - records_to_table produces a flat row dict

It does NOT assert specific values — correctness evaluation is for the
benchmark, not this script. It only asserts structural correctness.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("smoke_test")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline 2 smoke test")
    p.add_argument("--openai-key",  default=os.environ.get("OPENAI_API_KEY",  ""))
    p.add_argument("--tavily-key",  default=os.environ.get("TAVILY_API_KEY",  ""))
    p.add_argument("--model",       default="gpt-4o-mini",
                   help="OpenAI model (default: gpt-4o-mini)")
    p.add_argument("--cache-dir",   default=".retrieval_cache",
                   help="Tavily cache directory (default: .retrieval_cache)")
    p.add_argument("--no-cache",    action="store_true",
                   help="Disable Tavily disk cache")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Build a minimal TableSpec — one entity, two attributes
#
# Berlin, Germany is a good smoke-test entity:
#   - Unambiguous when "Germany" is in the query (tests disambiguation context)
#   - Population is widely reported  → expect a filled cell
#   - Current mayor changes occasionally → tests recency fusion
# ---------------------------------------------------------------------------

def _build_spec():
    from input_layer.models import (
        AttributeSchema, AttributeType, CellValue,
        Entity, InputMode, TableSpec,
    )

    entity = Entity(
        name="Berlin",
        prefilled_values={
            # One prefilled value — gives the LLM disambiguation context
            # and lets us verify prefilled values are not re-extracted.
            "country": CellValue(value="Germany", source="input", confidence=1.0),
        },
    )

    attributes = [
        AttributeSchema(
            name="Country",
            key="country",
            attr_type=AttributeType.CATEGORICAL,
            description="Country the city is located in.",
        ),
        AttributeSchema(
            name="Population",
            key="population",
            attr_type=AttributeType.NUMERICAL,
            unit="millions",
            description="City population in millions, most recent available figure.",
        ),
        AttributeSchema(
            name="Current Mayor",
            key="mayor",
            attr_type=AttributeType.CATEGORICAL,
            description="Current governing mayor as of 2026.",
        ),
    ]

    return TableSpec(
        entities=[entity],
        attributes=attributes,
        input_mode=InputMode.SCHEMA_ENTITY_LIST,
        table_title="Smoke Test — Cities",
        entity_type="city",
    )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    if not args.openai_key:
        logger.error("No OpenAI API key. Pass --openai-key or set OPENAI_API_KEY.")
        sys.exit(1)
    if not args.tavily_key:
        logger.error("No Tavily API key. Pass --tavily-key or set TAVILY_API_KEY.")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # 1. Build spec
    # ------------------------------------------------------------------ #
    logger.info("=== Step 1: Building TableSpec ===")
    spec = _build_spec()
    logger.info(
        "TableSpec: %d entity, %d attributes | cells to fill: %s",
        spec.n_entities, spec.n_attributes, spec.cells_to_fill(),
    )

    # ------------------------------------------------------------------ #
    # 2. Retrieval
    # ------------------------------------------------------------------ #
    logger.info("=== Step 2: Retrieval ===")
    from web_retrieval import TavilyRetriever, retrieve_for_entities

    retriever = TavilyRetriever(
        api_key=args.tavily_key,
        top_k=3,                        # 3 docs is enough to smoke-test; saves cost
        search_depth="basic",           # basic depth is cheaper than advanced
        cache_dir=None if args.no_cache else args.cache_dir,
        entity_type=spec.entity_type,
    )

    retrieval_results = retrieve_for_entities(spec, retriever)
    result = retrieval_results["Berlin"]

    if result.error:
        logger.error("Retrieval failed: %s", result.error)
        sys.exit(1)

    logger.info(
        "Retrieved %d docs | cached=%s | %.0f ms",
        len(result.results), result.cached, result.retrieval_time_ms,
    )
    for i, doc in enumerate(result.results, 1):
        logger.info("  [%d] %s (%s)", i, doc.title, doc.url)

    # ------------------------------------------------------------------ #
    # 3. Chain
    # ------------------------------------------------------------------ #
    logger.info("=== Step 3: P2Chain ===")
    from web_retrieval import format_context_for_prompt
    from p2_record_oriented.chain import P2Chain

    chain = P2Chain(
        provider="openai",
        api_key=args.openai_key,
        model=args.model,
    )

    entity     = spec.entities[0]
    all_attrs  = spec.attributes
    target_attrs = [
        a for a in all_attrs
        if not (entity.get_cell(a.key) and not entity.get_cell(a.key).is_missing())
    ]
    context    = format_context_for_prompt(result, top_k=3)
    source_url_map = {i + 1: doc.url for i, doc in enumerate(result.results)}

    logger.info(
        "Target attributes: %s", [a.key for a in target_attrs]
    )

    fused_cells, in_tok, out_tok = chain.run(
        entity=entity,
        target_attrs=target_attrs,
        all_attrs=all_attrs,
        context=context,
        entity_type=spec.entity_type,
        source_url_map=source_url_map,
        confidence_threshold=0.5,
    )

    # ------------------------------------------------------------------ #
    # 4. Assertions
    # ------------------------------------------------------------------ #
    logger.info("=== Step 4: Assertions ===")

    assert in_tok  > 0, "input_tokens should be non-zero"
    assert out_tok > 0, "output_tokens should be non-zero"
    logger.info("Token counts OK | in=%d out=%d", in_tok, out_tok)

    assert set(fused_cells.keys()) == {a.key for a in target_attrs}, (
        f"fused_cells keys mismatch: {set(fused_cells.keys())} "
        f"vs expected {set(a.key for a in target_attrs)}"
    )
    logger.info("fused_cells keys OK: %s", list(fused_cells.keys()))

    for key, cell in fused_cells.items():
        if cell.is_null:
            logger.warning(
                "  %-20s → NULL  (reason: %s)", key, cell.null_reason
            )
        else:
            logger.info(
                "  %-20s → %-30r  confidence=%.2f  source=%s",
                key, cell.value, cell.confidence, cell.winning_source_url,
            )
        # null_reason must be set whenever value is None (Pydantic enforces this,
        # but assert here too so the error message is clear in the smoke test)
        if cell.is_null:
            assert cell.null_reason, f"{key}: null cell missing null_reason"

    # ------------------------------------------------------------------ #
    # 5. records_to_table
    # ------------------------------------------------------------------ #
    logger.info("=== Step 5: records_to_table ===")
    from p2_record_oriented.models import EntityRecord
    from p2_record_oriented.runner import records_to_table

    record = EntityRecord(
        entity_name=entity.name,
        fused_cells=fused_cells,
        llm_input_tokens=in_tok,
        llm_output_tokens=out_tok,
    )
    records  = {entity.name: record}
    flat_row = records_to_table(records, spec)

    assert entity.name in flat_row, "Entity missing from flat table"
    row = flat_row[entity.name]
    assert set(row.keys()) == set(spec.attribute_keys), (
        f"Row keys mismatch: {set(row.keys())} vs {set(spec.attribute_keys)}"
    )
    # Prefilled value must be carried through
    assert row["country"] == "Germany", (
        f"Prefilled 'country' should be 'Germany', got {row['country']!r}"
    )
    logger.info("records_to_table OK | row=%s", json.dumps(row, default=str))

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    logger.info("=== Smoke test PASSED ===")
    logger.info(
        "Cost estimate: ~%d tokens total (~$%.4f at gpt-4o-mini rates)",
        in_tok + out_tok,
        (in_tok * 0.00000015) + (out_tok * 0.0000006),
    )


if __name__ == "__main__":
    main()