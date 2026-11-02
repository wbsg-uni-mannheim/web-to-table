"""
Loaders for the fixed inputs of a dataset: schema.json and
ground_truth.json.

They are shared by every run on the dataset and are not run files, so
they are kept apart from reader.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from pydantic import BaseModel

from input_layer.normalizer import AttributeSchema, _coerce_attribute

PathLike = Union[str, Path]


class DatasetSchema(BaseModel):
    """The attributes of a dataset, as in its schema.json."""
    table_title: str = ""
    entity_type: str = ""
    attributes: List[AttributeSchema] = []

    @property
    def attribute_keys(self) -> List[str]:
        return [a.key for a in self.attributes]

    @property
    def attr_key_map(self) -> Dict[str, AttributeSchema]:
        return {a.key: a for a in self.attributes}


def load_dataset_schema(path: PathLike) -> DatasetSchema:
    """Read a schema.json ({"table_title", "entity_type", "schema": [...]},
    with "attributes" accepted instead of "schema"). Each attribute is
    coerced as by the Input Layer, so its key is derived from its name.
    The schema is not validated here."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    attrs_raw = data.get("schema", data.get("attributes", []))
    return DatasetSchema(
        table_title=data.get("table_title", ""),
        entity_type=data.get("entity_type", ""),
        attributes=[_coerce_attribute(a) for a in attrs_raw],
    )


@dataclass
class GroundTruthEntity:
    """Reference values of one entity, and metadata such as coverage."""
    entity_name: str
    values: Dict[str, Any]          # attr_key -> accepted value, or list of accepted alternatives
    meta: Dict[str, Any] = field(default_factory=dict)  # e.g. {"coverage": "head"}


@dataclass
class DatasetGroundTruth:
    """Reference values of all entities of a dataset."""
    entity_type: str
    entities: Dict[str, GroundTruthEntity]


def load_ground_truth(
    path: PathLike,
    *,
    schema: Optional[DatasetSchema] = None,
    known_attr_keys: Optional[Iterable[str]] = None,
) -> DatasetGroundTruth:
    """Read a ground_truth.json ({entity_name: {attr_key: value, ...,
    "coverage": "head"}}).

    Keys must already be normalised attribute keys. A value is a single
    accepted value, a list of accepted alternatives, or null (gold-null).
    Keys not among the attribute keys (known_attr_keys if given, else the
    schema's) go to meta, which is how coverage reaches the stratified
    analyses. Without either, every key is treated as an attribute, so a
    schema should always be passed.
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