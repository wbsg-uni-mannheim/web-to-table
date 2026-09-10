"""Re-fuse candidates from a completed run's trace JSON under every resolver
in KNOWN_RESOLVERS, without repeating retrieval / entity-matching / extraction.

Usage:
    python -m scripts.sweep_fusion_resolvers <trace.json> [--out PATH]
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from core.models import KNOWN_RESOLVERS, CandidateValue
from input_layer.models import TableSpec
from output_layer.fusion import FusionRunner
from output_layer.trace import RunTrace


def load_trace(path: Path) -> RunTrace:
    return RunTrace.model_validate(json.loads(path.read_text()))


def candidates_by_entity_attr(trace: RunTrace) -> Dict[str, Dict[str, List[CandidateValue]]]:
    """Merge candidates_by_attr across every extraction StageCall, keyed by
    entity_name. Handles both P1 (one extraction call per attr) and P2/P3
    (one call covering several attrs)."""
    out: Dict[str, Dict[str, List[CandidateValue]]] = {}
    for call in trace.llm_calls.values():
        if call.stage != "extraction":
            continue
        bucket = out.setdefault(call.entity_name, {})
        for attr_key, cands in call.candidates_by_attr.items():
            bucket.setdefault(attr_key, []).extend(cands)
    return out


def sweep(spec: TableSpec, candidates: Dict[str, Dict[str, List[CandidateValue]]]) -> pd.DataFrame:
    """For every fused (entity, attr) cell, re-run fusion under every pool
    resolver. Fusion is per-attribute independent, so sweeping one attr in
    isolation (rather than all schemas at once) is equivalent and avoids
    unnecessary PyDI engine construction for untouched attributes."""
    attr_map = {a.key: a for a in spec.attributes}
    rows = []
    for entity_name, attr_candidates in candidates.items():
        for attr_key, cands in attr_candidates.items():
            if not cands:
                continue
            base_schema = attr_map[attr_key]
            for resolver in sorted(KNOWN_RESOLVERS):
                swept_schema = base_schema.model_copy(update={"fusion_resolver": resolver})
                fused = FusionRunner().run(
                    entity_name=entity_name,
                    schemas=[swept_schema],
                    candidates={attr_key: cands},
                )[attr_key]
                rows.append({
                    "entity_name": entity_name,
                    "attr_key": attr_key,
                    "resolver": resolver,
                    "value": fused.value,
                    "is_null": fused.is_null,
                    "fusion_reason": fused.fusion_reason,
                    "winning_source_url": fused.winning_source_url,
                    "n_candidates": len(cands),
                })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_path", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    trace = load_trace(args.trace_path)
    spec = TableSpec.model_validate(trace.input_layer)
    candidates = candidates_by_entity_attr(trace)
    df = sweep(spec, candidates)

    out_path = args.out or args.trace_path.with_name(args.trace_path.stem + "_resolver_sweep.csv")
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows -> {out_path}")


if __name__ == "__main__":
    main()