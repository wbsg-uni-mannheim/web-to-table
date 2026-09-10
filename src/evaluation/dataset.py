"""
Dataset-level loaders: schema.json and ground_truth.json.

These are NOT run artifacts -- they're the fixed per-dataset inputs (one
schema.json + one ground_truth.json per dataset folder), shared across every
run/pipeline evaluated against that dataset. Kept separate from reader.py
(which only knows about run trace files).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from pydantic import BaseModel, ConfigDict

PathLike = Union[str, Path]


try:
    # Prefer the real implementation when input_layer is importable (e.g.
    # evaluation run from within the full project repo) -- guarantees the
    # derived key always matches what the pipeline actually produced.
    from input_layer.models import normalize_key  # type: ignore
except ImportError:
    def normalize_key(name: str) -> str:
        """Fallback copy of input_layer.models.normalize_key (used only
        when input_layer isn't on the path). Lowercase, strip parens/
        brackets and common superscripts, spaces/hyphens -> underscores.
        Keep this in sync with input_layer.models.normalize_key if it changes.
        e.g. 'Population (millions)' -> 'population_millions'
             'Area km²'              -> 'area_km2'
        """
        return (
            name.lower()
            .replace("(", "").replace(")", "")
            .replace("[", "").replace("]", "")
            .replace("²", "2").replace("³", "3")
            .replace(" ", "_")
            .replace("-", "_")
        )


class AttributeSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    key: str = ""  # derived via normalize_key(name) if not explicitly given
    attr_type: str = "unknown"
    unit: Optional[str] = None
    description: str = ""
    fusion_resolver: Optional[str] = None
    difficulty: Optional[str] = None

    def model_post_init(self, __context: Any) -> None:
        if not self.key:
            self.key = normalize_key(self.name)


class DatasetSchema(BaseModel):
    model_config = ConfigDict(extra="allow")

    table_title: str = ""
    entity_type: str = ""
    attributes: List[AttributeSpec] = []

    @property
    def attribute_keys(self) -> List[str]:
        return [a.key for a in self.attributes]

    @property
    def attr_key_map(self) -> Dict[str, AttributeSpec]:
        return {a.key: a for a in self.attributes}


def load_dataset_schema(path: PathLike) -> DatasetSchema:
    """Reads {"table_title", "entity_type", "schema": [...]} and derives
    each attribute's key from its display name."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    attrs_raw = data.get("schema", data.get("attributes", []))
    return DatasetSchema(
        table_title=data.get("table_title", ""),
        entity_type=data.get("entity_type", ""),
        attributes=[AttributeSpec.model_validate(a) for a in attrs_raw],
    )


@dataclass
class GroundTruthEntity:
    entity_name: str
    values: Dict[str, Any]          # attr_key -> accepted value, or list of accepted alternatives
    meta: Dict[str, Any] = field(default_factory=dict)  # e.g. {"coverage": "head"}


@dataclass
class DatasetGroundTruth:
    entity_type: str
    entities: Dict[str, GroundTruthEntity]


def load_ground_truth(
    path: PathLike,
    *,
    schema: Optional[DatasetSchema] = None,
    known_attr_keys: Optional[Iterable[str]] = None,
) -> DatasetGroundTruth:
    """Reads {entity_name: {attr_key: value, ..., "coverage": "head"}}.

    Ground truth keys are expected to already be attr_key-normalized (per
    project convention -- no normalize_key applied here). Any key not in
    `schema.attribute_keys` / `known_attr_keys` (e.g. "coverage") is kept
    on `.meta` instead of `.values`, so it doesn't silently get treated as
    an attribute during matching. If neither is given, everything is put
    in `.values` (best-effort; meta fields would leak in as if they were
    attributes -- pass a schema to avoid this).
    """
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)

    known = set(known_attr_keys) if known_attr_keys is not None else (
        set(schema.attribute_keys) if schema is not None else None
    )

    entities: Dict[str, GroundTruthEntity] = {}
    for name, raw in data.items():
        if known is not None:
            values = {k: v for k, v in raw.items() if k in known}
            meta = {k: v for k, v in raw.items() if k not in known}
        else:
            values, meta = dict(raw), {}
        entities[name] = GroundTruthEntity(entity_name=name, values=values, meta=meta)

    return DatasetGroundTruth(entity_type=schema.entity_type if schema else "", entities=entities)
