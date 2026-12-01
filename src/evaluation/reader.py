"""
Reader for the run files written by output_layer.io.

<stem>.json (run_info, run_summary, input_layer, cells) is the main file
and is always loaded. The stage attribution, case exports and P3 analyses
also join <stem>.calls.json, <stem>.retrieval.json and, for P3,
<stem>.turns.json, by call_id and entity name. This module only reads.

Usage:
    run = load_run("data/city/output/city_p2_unfilled/<stem>.json")
    run.trace.run_info.pipeline   # "p2_record_wise"
    run.calls()                   # <stem>.calls.json, loaded on first use
    run.retrieval()               # <stem>.retrieval.json
    run.turns()                   # <stem>.turns.json, None for P1/P2

    runs = load_runs("data/", dataset="city")
    rows = list(iter_cells(runs))
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Union

from .schemas import LeanRunTrace
from core.models import StageCall, RetrievalCallMeta, AgentTurn
from output_layer.trace import CellReport

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

# Top-level keys that identify a main trace file (<stem>.json). Detection is
# by content, not by file name, so it works for any folder layout.
_TRACE_SIGNATURE = {"run_info", "run_summary", "input_layer", "cells"}


class TraceLoadError(RuntimeError):
    """Raised when a file that looked like a trace fails to parse into one."""


def _read_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _unwrap(data: object, key: str) -> object:
    """Return data[key] if a sibling file wraps its payload under the
    RunTrace field name (e.g. {"llm_calls": {...}}), else data itself."""
    if isinstance(data, dict) and key in data and isinstance(data[key], (dict, list)):
        return data[key]
    return data


def _looks_like_trace(data: object) -> bool:
    return isinstance(data, dict) and _TRACE_SIGNATURE.issubset(data.keys())


@dataclass
class RunArtifact:
    """One run: <stem>.json, loaded at once, plus the sibling files, loaded
    on first access and cached.

    stem_path is the path to <stem>.json. Siblings are
    <stem>.calls.json, <stem>.retrieval.json and <stem>.turns.json in the
    same folder. A sibling that is missing or fails to parse returns None
    (the failure is logged).
    """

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
        """Return {call_id: StageCall} from <stem>.calls.json, or None."""
        if not self._calls_loaded:
            self._calls = self._load_mapping(self._sibling("calls"), "llm_calls", StageCall)
            self._calls_loaded = True
        return self._calls

    def retrieval(self) -> Optional[Dict[str, List[RetrievalCallMeta]]]:
        """Return {entity_name: [RetrievalCallMeta]} from
        <stem>.retrieval.json, or None."""
        if not self._retrieval_loaded:
            self._retrieval = self._load_list_mapping(
                self._sibling("retrieval"), "retrieval", RetrievalCallMeta
            )
            self._retrieval_loaded = True
        return self._retrieval

    def turns(self) -> Optional[Dict[str, List[AgentTurn]]]:
        """Return {entity_name: [AgentTurn]} from <stem>.turns.json, or
        None (always for P1 and P2, which write no turns file)."""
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
    """True if the cell was prefilled in the input (cell_source "input")."""
    return cell.cell_source == "input"


def non_prefilled_cells(run: RunArtifact) -> Dict[str, CellReport]:
    """Return the cells the pipeline had to fill, i.e. all cells that were
    not prefilled. Coverage, correctness and consistency are scoped to
    them."""
    return {k: c for k, c in run.trace.cells.items() if not is_prefilled(c)}

# Names used in traces written before the terminology update.
_PIPELINE_ALIASES = {
    "p1_value_oriented":  "p1_value_wise",
    "p2_record_oriented": "p2_record_wise",
    "p3_agent_oriented":  "p3_adaptive_rag",
}

def _normalise_run_info(data: dict) -> None:
    """Rename old pipeline and input-mode values in run_info, in place, so
    that old and new traces load with the current names. The file on disk
    is not changed."""
    ri = data.get("run_info")
    if not isinstance(ri, dict):
        return
    ri["pipeline"] = _PIPELINE_ALIASES.get(ri.get("pipeline"), ri.get("pipeline"))
    mode = str(ri.get("input_mode", "")).lower()
    if "partial" in mode:
        ri["input_mode"] = "partially_filled_table"
    elif "schema_entity_list" in mode or "unfilled" in mode:
        ri["input_mode"] = "unfilled_table"

def load_run(stem_path: PathLike) -> RunArtifact:
    """Load one run from its <stem>.json, or from a folder that contains
    exactly one trace file.

    Raises:
        TraceLoadError: If the file is not a trace, or the folder holds no
            trace or several.
    """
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
    _normalise_run_info(data)
    trace = LeanRunTrace.model_validate(data)
    return RunArtifact(stem_path=path, trace=trace)


def discover_run_stems(root: PathLike) -> List[Path]:
    """Return the paths of all main trace files under root, recursively and
    sorted. A file counts as one if it has the keys run_info, run_summary,
    input_layer and cells, so schema, ground-truth, input and sibling files
    are skipped."""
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
    """Load every run under root, optionally filtered by pipeline and
    dataset.

    Filters compare run_info.pipeline and run_info.dataset, not folder
    names. A file that raises TraceLoadError is logged and skipped. A trace
    that fails model validation raises.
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
    """Yield one flat record per cell across runs, with the run's identity
    (stem, dataset, pipeline, input mode, timestamps) and the cell's value
    and provenance. A reshape of <stem>.json only, no metric."""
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