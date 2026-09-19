"""
Evaluation reader (Web-to-Table, section 6.1: Evaluation Methodology).

Primary per-cell signal comes from <stem>.json (run_info, run_summary,
input_layer, cells). Deeper analyses (stage attribution 6.3.1, failure
pattern analysis 6.3.2, qualitative case review 6.3.3, and P3's
search-trace/query-decomposition analysis 6.4) additionally join in
<stem>.calls.json (llm_calls, full prompts), <stem>.retrieval.json
(retrieval metadata, source content not stripped), and <stem>.turns.json
(agent_turns, P3 only) -- keyed by call_id / entity_name, matching the ids
already carried on CellReport.

This module only reads. It does not compute metrics (section 6.2) or run
any analysis (section 6.3/6.4) -- those are separate modules that consume
RunArtifact / iter_cells() from here.

Usage:
    run = load_run("runs/city/p2_record_oriented/2026-09-01T12-00-00")
    run.trace.run_info.pipeline          # "p2_record_oriented"
    run.calls()                          # lazy-loads <stem>.calls.json, cached
    run.retrieval()                      # lazy-loads <stem>.retrieval.json, cached
    run.turns()                          # None for P1/P2, loads for P3

    runs = load_runs("runs/", dataset="city")
    rows = list(iter_cells(runs))        # flat per-cell records across all matched runs
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Union

from .schemas import LeanRunTrace  # only this stays local
from core.models import StageCall, RetrievalCallMeta, AgentTurn
from output_layer.trace import CellReport

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

# Top-level keys that identify a file as a lean run-trace (<stem>.json), as
# opposed to schema.json, ground_truth.json, type_i.json, or the sibling
# .calls/.retrieval/.turns files -- content-based, not filename-based, so
# discovery doesn't depend on any particular naming/directory convention.
_TRACE_SIGNATURE = {"run_info", "run_summary", "input_layer", "cells"}


class TraceLoadError(RuntimeError):
    """Raised when a file that looked like a trace fails to parse into one."""


def _read_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _unwrap(data: object, key: str) -> object:
    """Sibling files (.calls/.retrieval/.turns) are assumed to wrap their
    payload under the RunTrace field name (e.g. {"llm_calls": {...}}), to
    mirror RunTrace's own field names. Tolerate the bare payload too, in case
    a given io.py revision writes it unwrapped."""
    if isinstance(data, dict) and key in data and isinstance(data[key], (dict, list)):
        return data[key]
    return data


def _looks_like_trace(data: object) -> bool:
    return isinstance(data, dict) and _TRACE_SIGNATURE.issubset(data.keys())


@dataclass
class RunArtifact:
    """One run: the always-loaded lean trace, plus lazy accessors for the
    heavier sibling files. `stem_path` is the path to <stem>.json; siblings
    are resolved by replacing that suffix."""

    stem_path: Path
    trace: LeanRunTrace
    _calls: Optional[Dict[str, StageCall]] = field(default=None, repr=False)
    _calls_loaded: bool = field(default=False, repr=False)
    _retrieval: Optional[Dict[str, List[RetrievalCallMeta]]] = field(default=None, repr=False)
    _retrieval_loaded: bool = field(default=False, repr=False)
    _turns: Optional[Dict[str, List[AgentTurn]]] = field(default=None, repr=False)
    _turns_loaded: bool = field(default=False, repr=False)

    # -- convenience passthroughs -------------------------------------------------
    @property
    def pipeline(self) -> str:
        return self.trace.run_info.pipeline

    @property
    def dataset(self) -> str:
        return self.trace.run_info.dataset

    @property
    def run_dir(self) -> Path:
        return self.stem_path.parent

    def _sibling(self, suffix: str) -> Path:
        # stem_path is .../<stem>.json -> .../<stem>.<suffix>.json
        name = self.stem_path.name
        assert name.endswith(".json")
        base = name[: -len(".json")]
        return self.stem_path.with_name(f"{base}.{suffix}.json")

    # -- lazy joins ----------------------------------------------------------------
    def calls(self) -> Optional[Dict[str, StageCall]]:
        """<stem>.calls.json -> {call_id: StageCall}. None if file absent."""
        if not self._calls_loaded:
            self._calls = self._load_mapping(self._sibling("calls"), "llm_calls", StageCall)
            self._calls_loaded = True
        return self._calls

    def retrieval(self) -> Optional[Dict[str, List[RetrievalCallMeta]]]:
        """<stem>.retrieval.json -> {entity_name: [RetrievalCallMeta, ...]}. None if absent."""
        if not self._retrieval_loaded:
            self._retrieval = self._load_list_mapping(
                self._sibling("retrieval"), "retrieval", RetrievalCallMeta
            )
            self._retrieval_loaded = True
        return self._retrieval

    def turns(self) -> Optional[Dict[str, List[AgentTurn]]]:
        """<stem>.turns.json -> {entity_name: [AgentTurn, ...]}. P3 only;
        None for P1/P2 where the file is omitted entirely, or if missing."""
        if not self._turns_loaded:
            self._turns = self._load_list_mapping(self._sibling("turns"), "agent_turns", AgentTurn)
            self._turns_loaded = True
        return self._turns

    @staticmethod
    def _load_mapping(path: Path, key: str, model) -> Optional[Dict]:
        if not path.exists():
            return None
        try:
            raw = _unwrap(_read_json(path), key)
            if not isinstance(raw, dict):
                raise TraceLoadError(f"{path}: expected a mapping under {key!r}")
            return {k: model.model_validate(v) for k, v in raw.items()}
        except Exception as exc:  # noqa: BLE001 - surfaced via logger, not fatal to caller
            logger.warning("Failed to load %s: %s", path, exc)
            return None

    @staticmethod
    def _load_list_mapping(path: Path, key: str, model) -> Optional[Dict]:
        if not path.exists():
            return None
        try:
            raw = _unwrap(_read_json(path), key)
            if not isinstance(raw, dict):
                raise TraceLoadError(f"{path}: expected a mapping under {key!r}")
            return {k: [model.model_validate(item) for item in v] for k, v in raw.items()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load %s: %s", path, exc)
            return None

def is_prefilled(cell: CellReport) -> bool:
    """True iff this cell arrived pre-filled in the input (Type II), per
    the assembler's source stamp -- not a re-derivation from TableSpec,
    just a read of what output_layer already decided."""
    return cell.cell_source == "input"


def non_prefilled_cells(run: RunArtifact) -> Dict[str, CellReport]:
    """Cells the pipeline was actually asked to fill."""
    return {k: c for k, c in run.trace.cells.items() if not is_prefilled(c)}

def load_run(stem_path: PathLike) -> RunArtifact:
    """Load a single run from its <stem>.json path (or a bare .json path
    with the trace-signature keys)."""
    path = Path(stem_path)
    if path.is_dir():
        candidates = discover_run_stems(path)
        if not candidates:
            raise TraceLoadError(f"No trace file found under directory {path}")
        if len(candidates) > 1:
            raise TraceLoadError(
                f"{len(candidates)} trace files found under {path}; "
                "pass an exact <stem>.json path, or use load_runs() for a folder of runs."
            )
        path = candidates[0]

    data = _read_json(path)
    if not _looks_like_trace(data):
        raise TraceLoadError(f"{path} does not look like a lean run trace (<stem>.json)")
    trace = LeanRunTrace.model_validate(data)
    return RunArtifact(stem_path=path, trace=trace)


def discover_run_stems(root: PathLike) -> List[Path]:
    """Find every lean-trace (<stem>.json) file under `root`, recursively.
    Identified by content signature, not filename, so it can't be confused
    with schema.json / ground_truth.json / input/type_i.json / the
    .calls.json / .retrieval.json / .turns.json siblings, regardless of the
    directory layout (runs/<dataset>/<pipeline>/..., or flat, etc.)."""
    root = Path(root)
    stems: List[Path] = []
    for path in root.rglob("*.json"):
        name = path.name
        if name.endswith((".calls.json", ".retrieval.json", ".turns.json")):
            continue
        try:
            data = _read_json(path)
        except (json.JSONDecodeError, OSError) as exc:
            logger.debug("Skipping unreadable file %s: %s", path, exc)
            continue
        if _looks_like_trace(data):
            stems.append(path)
    return sorted(stems)


def load_runs(
    root: PathLike,
    *,
    pipeline: Optional[str] = None,
    dataset: Optional[str] = None,
) -> List[RunArtifact]:
    """Batch-load every run under a folder of runs/pipelines/datasets.

    Filters are applied post-load against run_info.pipeline / run_info.dataset
    (exact match), not against directory names, so an unconventional layout
    still filters correctly. A single unreadable/corrupt run is logged and
    skipped rather than failing the whole batch.
    """
    runs: List[RunArtifact] = []
    for stem in discover_run_stems(root):
        try:
            run = load_run(stem)
        except TraceLoadError as exc:
            logger.warning("Skipping %s: %s", stem, exc)
            continue
        if pipeline is not None and run.pipeline != pipeline:
            continue
        if dataset is not None and run.dataset != dataset:
            continue
        runs.append(run)
    return runs


def iter_cells(runs: Iterable[RunArtifact]) -> Iterator[dict]:
    """Flatten cells across one or more runs into per-cell records, each
    tagged with its run's identifying context. This is the "primary per-cell
    signal" the doc describes -- a thin reshape of <stem>.json only, no
    metric computation. Downstream metric/analysis modules consume this.
    """
    for run in runs:
        info = run.trace.run_info
        for key, cell in run.trace.cells.items():
            yield {
                "run_stem": str(run.stem_path),
                "dataset": info.dataset,
                "pipeline": info.pipeline,
                "table_title": info.table_title,
                "input_mode": info.input_mode,
                "started_at": info.started_at,
                "finished_at": info.finished_at,
                "cell_key": key,
                "entity_name": cell.entity_name,
                "attr_key": cell.attr_key,
                "value": cell.value,
                "raw_value": cell.raw_value,
                "is_null": cell.is_null,
                "null_reason": cell.null_reason,
                "n_candidates": len(cell.candidates),
                "resolver": cell.resolver,
                "cell_source": cell.cell_source,
                "is_prefilled": is_prefilled(cell),
                "cast_error": cell.cast_error,
                "winning_source_url": cell.winning_source_url,
                "agent_final_tag": cell.agent_final_tag,
            }
