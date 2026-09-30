"""
Fusion Sweeper
python scripts/sweep_fusion.py data/city/output/city_p1_28092026/subset_type_i.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from core.models import KNOWN_RESOLVERS, CandidateValue  # noqa: E402
from input_layer.models import TableSpec                 # noqa: E402
from output_layer.fusion import FusionRunner             # noqa: E402


def candidates_from_cells(trace: dict) -> Dict[str, Dict[str, List[CandidateValue]]]:
    """Same pre-fusion (canonicalized) candidates the output layer fused."""
    out: Dict[str, Dict[str, List[CandidateValue]]] = {}
    for cell in trace["cells"].values():
        if cell.get("cell_source") == "input":
            continue
        out.setdefault(cell["entity_name"], {})[cell["attr_key"]] = [
            CandidateValue.model_validate(c) for c in cell.get("candidates") or []
        ]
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

    trace = json.loads(args.trace_path.read_text(encoding="utf-8"))
    spec = TableSpec.model_validate(trace["input_layer"])
    candidates = candidates_from_cells(trace)
    df = sweep(spec, candidates)

    out_path = args.out or args.trace_path.with_name(args.trace_path.stem + "_resolver_sweep.csv")
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows -> {out_path}")


if __name__ == "__main__":
    main()