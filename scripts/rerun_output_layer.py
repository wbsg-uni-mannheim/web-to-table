#!/usr/bin/env python
"""
Re-run only the Output Layer (fusion, casting, assembly, trace) on saved
runs, without retrieval or model calls. Used after changing
output_layer/fusion.py or caster.py.

Reads every main trace file under --data-root (or the --stems files), with
its .calls, .retrieval and, for P3, .turns siblings. The pre-fusion
candidates come from cells[].candidates.

Writes <stem>.json and <stem>.csv in place, the only files fusion can
change. Before the first rewrite, the run's original files are copied to
--archive-dir, which should lie outside data/ so that the evaluation does
not find them. run_info.config_hash becomes
"<original>+output_layer@<git HEAD>", so commit first.

Examples:
    python scripts/rerun_output_layer.py --pipeline p2
    python scripts/rerun_output_layer.py --pipeline p1 p3 --dataset city athlete
    python scripts/rerun_output_layer.py --pipeline all --dry-run -v
    python scripts/rerun_output_layer.py --stems data/city/output/<folder>/<stem>.json
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR      = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from core.models import AgentTurn, CandidateValue, RetrievalCallMeta, RunInfo, StageCall  # noqa: E402
from input_layer.models import TableSpec                                                  # noqa: E402
from output_layer import assemble, build_run_trace, write_run_trace  # noqa: E402
from output_layer.fusion import FusionRunner                                              # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("rerun_output_layer")

PIPELINES = {"p1": "p1_value_oriented", "p2": "p2_record_oriented", "p3": "p3_agent_oriented"}
TRACE_KEYS = {"run_info", "run_summary", "input_layer", "cells"}
SIDECAR_SUFFIXES = (".calls.json", ".retrieval.json", ".turns.json")
RUN_FILE_SUFFIXES = (".json", *SIDECAR_SUFFIXES, ".csv")
HASH_TAG = "+output_layer@"
DEFAULT_ARCHIVE = PROJECT_ROOT / "archive" / "pre_rerun"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _unwrap(data: Any, key: str) -> Any:
    """Tolerate both a bare dict and a {key: {...}} wrapped shape."""
    if isinstance(data, dict) and len(data) == 1 and key in data:
        return data[key]
    return data


def _stem(path: Path) -> str:
    """File name without ".json"."""
    return path.name[: -len(".json")]


def _git_commit() -> str:
    """Current git commit, or "unknown"."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _rerun_hash(old: Optional[str]) -> str:
    """Keep the original commit, record the commit the output layer now runs at
    (idempotent across repeated re-runs)."""
    base = (old or "unknown").split(HASH_TAG)[0]
    return f"{base}{HASH_TAG}{_git_commit()}"


def discover_traces(root: Path) -> Iterator[Tuple[Path, dict]]:
    """Yield (path, content) of every main trace file under root, found by
    its keys (any folder layout). Hidden folders and sibling files are
    skipped."""
    for p in sorted(root.rglob("*.json")):
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if p.name.endswith(SIDECAR_SUFFIXES):
            continue
        try:
            data = _load_json(p)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and TRACE_KEYS <= data.keys():
            yield p, data


def candidates_from_trace(trace: dict) -> Dict[str, Dict[str, List[CandidateValue]]]:
    """Rebuild {entity_name: {attr_key: candidates}} from cells[].candidates.
    Prefilled cells get no entry."""
    out: Dict[str, Dict[str, List[CandidateValue]]] = {}
    for cell in trace["cells"].values():
        per_entity = out.setdefault(cell["entity_name"], {})
        if cell.get("cell_source") == "input":                     # prefilled: nothing to fuse
            continue
        per_entity[cell["attr_key"]] = [
            CandidateValue.model_validate(c) for c in cell.get("candidates") or []
        ]
    return out


def _load_sidecar(base: Path, stem: str, suffix: str, key: str, required: bool) -> Any:
    """Load a sibling file, or None if it is missing and not required.

    Raises:
        FileNotFoundError: If a required sibling file is missing.
    """
    path = base / f"{stem}{suffix}"
    if not path.exists():
        if required:
            raise FileNotFoundError(f"missing {path.name} next to {stem}.json")
        return None
    return _unwrap(_load_json(path), key)


# ---------------------------------------------------------------------------
# Re-run one run
# ---------------------------------------------------------------------------

def rerun_one(path: Path, trace: dict, fusion_runner: FusionRunner):
    """Re-fuse one run from its stored candidates and rebuild its trace.

    The calls and retrieval files are required, and the turns file for P3.
    Logs a warning if the number of loaded candidates differs from
    run_summary.

    Returns:
        (new RunTrace, new AssembledTable).

    Raises:
        RuntimeError: If run_summary reports candidates but the trace stores
            none, so the run cannot be re-fused.
    """
    stem, base = _stem(path), path.parent
    is_p3 = trace["run_info"]["pipeline"] == PIPELINES["p3"]

    calls_raw = _load_sidecar(base, stem, ".calls.json", "llm_calls", required=True)
    retr_raw = _load_sidecar(base, stem, ".retrieval.json", "retrieval", required=True)
    turns_raw = _load_sidecar(base, stem, ".turns.json", "agent_turns", required=is_p3)

    run_info = RunInfo.model_validate(
        {**trace["run_info"], "config_hash": _rerun_hash(trace["run_info"].get("config_hash"))}
    )
    spec = TableSpec.model_validate(trace["input_layer"])
    calls = [StageCall.model_validate(c)
             for c in (calls_raw.values() if isinstance(calls_raw, dict) else calls_raw)]
    retrieval = {e: [RetrievalCallMeta.model_validate(m) for m in metas]
                 for e, metas in retr_raw.items()}
    agent_turns = ({e: [AgentTurn.model_validate(t) for t in ts] for e, ts in turns_raw.items()}
                   if turns_raw else None)

    cbe = candidates_from_trace(trace)
    n_loaded = sum(len(v) for per_e in cbe.values() for v in per_e.values())
    expected = trace["run_summary"].get("total_candidates")
    if expected and n_loaded == 0:
        raise RuntimeError("run_summary reports candidates but cells[].candidates is empty; "
                           "this run cannot be re-fused from its trace.")
    if expected is not None and n_loaded != expected:
        logger.warning("%s: loaded %d candidates, run_summary says %d", stem, n_loaded, expected)

    # run scripts pass pipeline=PIPELINE_LABEL, which equals run_info.pipeline
    assembled = assemble(spec, cbe, pipeline=run_info.pipeline, fusion_runner=fusion_runner)
    new_trace = build_run_trace(
        run_info=run_info, spec=spec, assembled_table=assembled, calls=calls,
        retrieval=retrieval, candidates_by_entity=cbe, agent_turns=agent_turns,
    )
    return new_trace, assembled


def changed_cells(old_cells: dict, assembled) -> List[Tuple[str, str, Any, Any]]:
    """Return (entity, attr_key, old value, new value) for every cell whose
    value changed."""
    changed = []
    for cell in old_cells.values():
        row = assembled.get_row(cell["entity_name"])
        new = row.cells.get(cell["attr_key"]) if row else None
        old_v, new_v = cell.get("value"), (new.value if new else None)
        if old_v != new_v:
            changed.append((cell["entity_name"], cell["attr_key"], old_v, new_v))
    return changed


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def archive_originals(src_json: Path, data_root: Path, archive_dir: Path) -> None:
    """Copy the run's files into archive_dir, keeping their path relative to
    data_root. Skipped if an archived copy exists, so the first original
    is never overwritten."""
    try:
        rel = src_json.parent.resolve().relative_to(data_root.resolve())
    except ValueError:
        rel = Path()
    dest = archive_dir / rel
    if (dest / src_json.name).exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    stem = _stem(src_json)
    for suffix in RUN_FILE_SUFFIXES:
        f = src_json.parent / f"{stem}{suffix}"
        if f.exists():
            shutil.copy2(f, dest / f.name)


def write_outputs(new_trace, assembled, *, src_json: Path) -> None:
    """Rewrite only <stem>.json and <stem>.csv; calls/retrieval/turns are unchanged."""
    with tempfile.TemporaryDirectory() as tmp:
        written = write_run_trace(new_trace, assembled, output_dir=Path(tmp), stem=_stem(src_json))
        for key in ("json", "csv"):
            shutil.copy2(written[key], src_json.parent / written[key].name)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _iter_targets(args) -> Iterator[Tuple[Path, dict]]:
    """The --stems files, or all traces under --data-root."""
    if args.stems:
        for p in args.stems:
            yield p, _load_json(p)
    else:
        yield from discover_traces(args.data_root)


def main(argv: Optional[List[str]] = None) -> int:
    """Re-fuse the selected runs. Returns 0 on success, 1 if any run
    failed, 2 if no run matched."""
    ap = argparse.ArgumentParser(description="Re-run only the output layer on saved runs.")
    ap.add_argument("--pipeline", nargs="+", choices=[*PIPELINES, "all"], default=["all"],
                    help="which pipeline outputs to re-run (default: all)")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--dataset", nargs="+", default=None,
                    help="only these datasets (run_info.dataset, e.g. city athlete product)")
    ap.add_argument("--stems", nargs="+", type=Path, default=None,
                    help="explicit <stem>.json trace files (skips discovery)")
    ap.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE,
                    help=f"where originals are copied before the first rewrite "
                         f"(keep OUTSIDE --data-root; default: {DEFAULT_ARCHIVE.relative_to(PROJECT_ROOT)})")
    ap.add_argument("--no-archive", action="store_true", help="do not archive originals")
    ap.add_argument("--dry-run", action="store_true", help="fuse and report changes, write nothing")
    ap.add_argument("-v", "--verbose", action="store_true", help="list every changed cell")
    args = ap.parse_args(argv)

    wanted = (set(PIPELINES.values()) if "all" in args.pipeline
              else {PIPELINES[p] for p in args.pipeline})
    fusion_runner = FusionRunner()          # shared: caches PyDI engines across runs

    n_done = n_failed = 0
    for path, trace in _iter_targets(args):
        info = trace["run_info"]
        if info["pipeline"] not in wanted:
            continue
        if args.dataset and info.get("dataset") not in args.dataset:
            continue
        try:
            new_trace, assembled = rerun_one(path, trace, fusion_runner)
            changed = changed_cells(trace["cells"], assembled)
            print(f"{info['pipeline']:20s} {str(info.get('dataset')):8s} {path}")
            print(f"    cells changed: {len(changed)} | fill_rate "
                  f"{trace['run_summary'].get('fill_rate')} -> {new_trace.run_summary.get('fill_rate')}")
            if args.verbose:
                for ent, key, old_v, new_v in changed:
                    print(f"      {ent} :: {key}: {old_v!r} -> {new_v!r}")
            if not args.dry_run:
                if not args.no_archive:
                    archive_originals(path, args.data_root, args.archive_dir)
                write_outputs(new_trace, assembled, src_json=path)
            n_done += 1
        except Exception as exc:                                    # keep going on other runs
            logger.error("FAILED %s: %s", path, exc, exc_info=args.verbose)
            n_failed += 1

    print(f"\n{n_done} run(s) re-fused{' (dry run, nothing written)' if args.dry_run else ''}, "
          f"{n_failed} failed.")
    if n_done == 0 and n_failed == 0:
        print("No matching runs found (check --data-root / --pipeline / --dataset).")
        return 2
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())