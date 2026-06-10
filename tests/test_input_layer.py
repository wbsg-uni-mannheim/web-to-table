"""
test_input_layer.py

Comprehensive tests for the Input Layer:
    models.py, validators.py, normalizer.py, json_loader.py

Run with:
    pytest test_input_layer.py -v

Requirements:
    pytest
    The input_layer package must be importable (adjust sys.path below if needed).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Path setup — adjust if your package lives elsewhere
# ---------------------------------------------------------------------------
# sys.path.insert(0, str(Path(__file__).parent.parent))

from input_layer import (
    AttributeSchema,
    AttributeType,
    CellValue,
    Entity,
    InputMode,
    InputValidationError,
    TableSpec,
    from_json_file,
    from_partial_table,
    from_schema_entity_list,
    is_missing_raw,
    normalize,
    normalize_key,
)


# ===========================================================================
# models.py
# ===========================================================================

class TestCellValue:
    def test_is_missing_none(self):
        assert CellValue(value=None).is_missing()

    def test_is_missing_empty_string(self):
        assert CellValue(value="").is_missing()
        assert CellValue(value="  ").is_missing()

    def test_is_missing_sentinel_strings(self):
        for sentinel in ("n/a", "N/A", "na", "NA", "unknown", "Unknown", "none", "None", "-", "null", "NULL"):
            assert CellValue(value=sentinel).is_missing(), f"Expected '{sentinel}' to be missing"

    def test_not_missing_real_value(self):
        assert not CellValue(value=3.685).is_missing()
        assert not CellValue(value="Berlin").is_missing()
        assert not CellValue(value=0).is_missing()
        assert not CellValue(value=False).is_missing()

    def test_to_dict(self):
        cv = CellValue(value=42, source="input", confidence=0.9)
        d = cv.to_dict()
        assert d == {"value": 42, "source": "input", "confidence": 0.9}

    def test_to_dict_defaults(self):
        d = CellValue(value="hello").to_dict()
        assert d["source"] == "input"
        assert d["confidence"] is None


class TestIsMissingRaw:
    def test_none(self):
        assert is_missing_raw(None)

    def test_numeric_zero_not_missing(self):
        assert not is_missing_raw(0)
        assert not is_missing_raw(0.0)

    def test_bool_not_missing(self):
        assert not is_missing_raw(False)
        assert not is_missing_raw(True)

    def test_empty_string_variants(self):
        assert is_missing_raw("")
        assert is_missing_raw("   ")
        assert is_missing_raw("n/a")
        assert is_missing_raw("NULL")

    def test_real_string(self):
        assert not is_missing_raw("Germany")


class TestNormalizeKey:
    def test_lowercases(self):
        assert normalize_key("Population") == "population"

    def test_spaces_become_underscores(self):
        assert normalize_key("Founded Year") == "founded_year"

    def test_parentheses_stripped(self):
        assert normalize_key("Area (km²)") == "area_km2"

    def test_superscripts_replaced(self):
        assert normalize_key("Area km²") == "area_km2"
        assert normalize_key("Volume m³") == "volume_m3"

    def test_combined(self):
        assert normalize_key("Population (millions)") == "population_millions"


class TestAttributeSchema:
    def test_to_dict(self):
        a = AttributeSchema(
            name="Population", key="population",
            attr_type=AttributeType.NUMERICAL,
            description="City population", unit="millions",
        )
        d = a.to_dict()
        assert d["name"] == "Population"
        assert d["attr_type"] == "numerical"
        assert d["unit"] == "millions"


class TestEntity:
    def test_name_stripped(self):
        e = Entity(name="  Berlin  ")
        assert e.name == "Berlin"

    def test_empty_name_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            Entity(name="")

    def test_whitespace_only_name_raises(self):
        with pytest.raises(ValueError):
            Entity(name="   ")

    def test_display_name(self):
        e = Entity(name="Tokyo")
        assert e.display_name == "Tokyo"

    def test_get_set_cell(self):
        e = Entity(name="Paris")
        cv = CellValue(value=2.16)
        e.set_cell("population", cv)
        assert e.get_cell("population") is cv
        assert e.get_cell("nonexistent") is None

    def test_to_dict(self):
        e = Entity(name="Berlin", entity_type="city")
        e.set_cell("population", CellValue(value=3.685))
        d = e.to_dict()
        assert d["name"] == "Berlin"
        assert d["entity_type"] == "city"
        assert "population" in d["prefilled_values"]


class TestTableSpec:
    @pytest.fixture
    def simple_spec(self):
        attrs = [
            AttributeSchema(name="Population", key="population", attr_type=AttributeType.NUMERICAL),
            AttributeSchema(name="Mayor", key="mayor", attr_type=AttributeType.CATEGORICAL),
        ]
        entities = [Entity(name="Berlin"), Entity(name="Paris")]
        return TableSpec(entities=entities, attributes=attrs, input_mode=InputMode.SCHEMA_ENTITY_LIST)

    def test_shape(self, simple_spec):
        assert simple_spec.shape == (2, 2)

    def test_n_entities_n_attributes(self, simple_spec):
        assert simple_spec.n_entities == 2
        assert simple_spec.n_attributes == 2

    def test_attribute_keys(self, simple_spec):
        assert simple_spec.attribute_keys == ["population", "mayor"]

    def test_entity_names(self, simple_spec):
        assert simple_spec.entity_names == ["Berlin", "Paris"]

    def test_cells_to_fill_all_empty(self, simple_spec):
        cells = simple_spec.cells_to_fill()
        assert len(cells) == 4
        assert ("Berlin", "population") in cells
        assert ("Paris", "mayor") in cells

    def test_prefilled_density_empty(self, simple_spec):
        assert simple_spec.get_prefilled_density() == 0.0

    def test_prefilled_density_partial(self, simple_spec):
        simple_spec.entities[0].set_cell("population", CellValue(value=3.685))
        # 1 out of 4 cells filled
        assert simple_spec.get_prefilled_density() == pytest.approx(0.25)

    def test_prefilled_density_full(self, simple_spec):
        for e in simple_spec.entities:
            e.set_cell("population", CellValue(value=1.0))
            e.set_cell("mayor", CellValue(value="Someone"))
        assert simple_spec.get_prefilled_density() == pytest.approx(1.0)

    def test_missing_cell_treated_as_empty(self, simple_spec):
        simple_spec.entities[0].set_cell("population", CellValue(value=None))
        cells = simple_spec.cells_to_fill()
        assert ("Berlin", "population") in cells

    def test_set_cell_on_spec(self, simple_spec):
        simple_spec.set_cell("Berlin", "population", CellValue(value=3.685))
        assert simple_spec.entities[0].get_cell("population").value == 3.685

    def test_set_cell_unknown_entity_raises(self, simple_spec):
        with pytest.raises(KeyError, match="Vienna"):
            simple_spec.set_cell("Vienna", "population", CellValue(value=1.0))

    def test_to_dict_shape(self, simple_spec):
        d = simple_spec.to_dict()
        assert d["shape"] == [2, 2]
        assert d["input_mode"] == "schema_entity_list"
        assert len(d["entities"]) == 2
        assert len(d["attributes"]) == 2


# ===========================================================================
# validators.py
# ===========================================================================

from input_layer.validators import (
    validate_attribute_type,
    validate_entity_list,
    validate_no_duplicate_attribute_keys,
    validate_no_duplicate_entities,
    validate_partial_table,
    validate_schema,
)


class TestValidateAttributeType:
    @pytest.mark.parametrize("t", ["numerical", "categorical", "temporal", "text", "unknown"])
    def test_valid_types(self, t):
        validate_attribute_type(t, field="test")  # must not raise

    def test_invalid_type_raises(self):
        with pytest.raises(InputValidationError, match="Invalid attribute type"):
            validate_attribute_type("bogus", field="test")

    def test_case_insensitive(self):
        validate_attribute_type("NUMERICAL", field="test")


class TestValidateSchema:
    def test_valid_string_list(self):
        validate_schema(["Population", "Mayor"])

    def test_valid_dict_list(self):
        validate_schema([{"name": "Population", "attr_type": "numerical"}])

    def test_not_a_list_raises(self):
        with pytest.raises(InputValidationError, match="must be a list"):
            validate_schema("Population")

    def test_empty_list_raises(self):
        with pytest.raises(InputValidationError, match="empty"):
            validate_schema([])

    def test_empty_string_attribute_raises(self):
        with pytest.raises(InputValidationError, match="empty"):
            validate_schema([""])

    def test_dict_missing_name_raises(self):
        with pytest.raises(InputValidationError, match="missing non-empty 'name'"):
            validate_schema([{"attr_type": "numerical"}])

    def test_dict_invalid_attr_type_raises(self):
        with pytest.raises(InputValidationError, match="Invalid attribute type"):
            validate_schema([{"name": "Pop", "attr_type": "badtype"}])

    def test_invalid_attribute_type_raises(self):
        with pytest.raises(InputValidationError):
            validate_schema([42])


class TestValidateEntityList:
    def test_valid_string_list(self):
        validate_entity_list(["Berlin", "Paris"])

    def test_valid_dict_list(self):
        validate_entity_list([{"name": "Berlin"}])

    def test_not_a_list_raises(self):
        with pytest.raises(InputValidationError, match="must be a list"):
            validate_entity_list("Berlin")

    def test_empty_list_raises(self):
        with pytest.raises(InputValidationError, match="empty"):
            validate_entity_list([])

    def test_empty_string_raises(self):
        with pytest.raises(InputValidationError, match="empty string"):
            validate_entity_list([""])

    def test_dict_missing_name_raises(self):
        with pytest.raises(InputValidationError, match="missing a non-empty 'name'"):
            validate_entity_list([{"entity_type": "city"}])

    def test_invalid_type_raises(self):
        with pytest.raises(InputValidationError):
            validate_entity_list([123])


class TestValidateNoDuplicates:
    def test_no_duplicates_ok(self):
        validate_no_duplicate_entities(["Berlin", "Paris", "Tokyo"])

    def test_duplicate_entity_raises(self):
        with pytest.raises(InputValidationError, match="Duplicate entity"):
            validate_no_duplicate_entities(["Berlin", "Paris", "berlin"])

    def test_no_duplicate_keys_ok(self):
        validate_no_duplicate_attribute_keys(["population", "mayor", "founded_year"])

    def test_duplicate_key_raises(self):
        with pytest.raises(InputValidationError, match="Duplicate attribute key"):
            validate_no_duplicate_attribute_keys(["population", "mayor", "population"])


class TestValidatePartialTable:
    def _valid_table(self):
        return {
            "schema": [{"name": "Population", "attr_type": "numerical"}],
            "entities": [{"name": "Berlin", "values": {"Population": 3.685}}],
        }

    def test_valid_passes(self):
        validate_partial_table(self._valid_table())

    def test_not_dict_raises(self):
        with pytest.raises(InputValidationError, match="must be a dict"):
            validate_partial_table([])

    def test_missing_schema_raises(self):
        with pytest.raises(InputValidationError, match="Missing 'schema'"):
            validate_partial_table({"entities": []})

    def test_missing_entities_raises(self):
        with pytest.raises(InputValidationError, match="Missing 'entities'"):
            validate_partial_table({"schema": [{"name": "Population"}]})

    def test_empty_entities_raises(self):
        t = self._valid_table()
        t["entities"] = []
        with pytest.raises(InputValidationError, match="non-empty list"):
            validate_partial_table(t)

    def test_row_missing_name_raises(self):
        t = {"schema": [{"name": "Population"}], "entities": [{"values": {}}]}
        with pytest.raises(InputValidationError, match="missing non-empty 'name'"):
            validate_partial_table(t)

    def test_unknown_attribute_key_raises(self):
        t = {
            "schema": [{"name": "Population"}],
            "entities": [{"name": "Berlin", "values": {"Mayor": "Wegner"}}],
        }
        with pytest.raises(InputValidationError, match="unknown attributes"):
            validate_partial_table(t)

    def test_values_not_dict_raises(self):
        t = {
            "schema": [{"name": "Population"}],
            "entities": [{"name": "Berlin", "values": "bad"}],
        }
        with pytest.raises(InputValidationError, match="'values' must be a dict"):
            validate_partial_table(t)


# ===========================================================================
# normalizer.py
# ===========================================================================

class TestFromSchemaEntityList:
    SCHEMA = [
        {"name": "Population", "attr_type": "numerical", "unit": "millions"},
        {"name": "Mayor", "attr_type": "categorical"},
        "Founded Year",
    ]
    ENTITIES = ["Berlin", "Paris", {"name": "Tokyo", "entity_type": "city"}]

    def test_basic(self):
        spec = from_schema_entity_list(self.SCHEMA, self.ENTITIES)
        assert spec.n_entities == 3
        assert spec.n_attributes == 3
        assert spec.input_mode == InputMode.SCHEMA_ENTITY_LIST

    def test_attribute_keys_normalized(self):
        spec = from_schema_entity_list(self.SCHEMA, self.ENTITIES)
        keys = spec.attribute_keys
        assert "population" in keys
        assert "mayor" in keys
        assert "founded_year" in keys

    def test_attribute_type_parsed(self):
        spec = from_schema_entity_list(self.SCHEMA, self.ENTITIES)
        pop = next(a for a in spec.attributes if a.key == "population")
        assert pop.attr_type == AttributeType.NUMERICAL
        assert pop.unit == "millions"

    def test_string_attribute_gets_unknown_type(self):
        spec = from_schema_entity_list(self.SCHEMA, self.ENTITIES)
        fy = next(a for a in spec.attributes if a.key == "founded_year")
        assert fy.attr_type == AttributeType.UNKNOWN

    def test_entity_type_propagated(self):
        spec = from_schema_entity_list(self.SCHEMA, self.ENTITIES)
        tokyo = next(e for e in spec.entities if e.name == "Tokyo")
        assert tokyo.entity_type == "city"

    def test_table_title_and_entity_type(self):
        spec = from_schema_entity_list(
            self.SCHEMA, self.ENTITIES,
            table_title="World Cities", entity_type="city",
        )
        assert spec.table_title == "World Cities"
        assert spec.entity_type == "city"

    def test_all_cells_empty(self):
        spec = from_schema_entity_list(self.SCHEMA, self.ENTITIES)
        assert spec.get_prefilled_density() == 0.0
        assert len(spec.cells_to_fill()) == 9  # 3x3

    def test_duplicate_entity_raises(self):
        with pytest.raises(InputValidationError, match="Duplicate entity"):
            from_schema_entity_list(self.SCHEMA, ["Berlin", "Paris", "berlin"])

    def test_duplicate_attribute_key_raises(self):
        # Two attributes that normalise to the same key
        dup_schema = [{"name": "Population"}, {"name": "population"}]
        with pytest.raises(InputValidationError, match="Duplicate attribute key"):
            from_schema_entity_list(dup_schema, ["Berlin"])

    def test_empty_schema_raises(self):
        with pytest.raises(InputValidationError):
            from_schema_entity_list([], ["Berlin"])

    def test_empty_entities_raises(self):
        with pytest.raises(InputValidationError):
            from_schema_entity_list(self.SCHEMA, [])


class TestFromPartialTable:
    def _table(self):
        return {
            "schema": [
                {"name": "Population", "attr_type": "numerical", "unit": "millions"},
                {"name": "Mayor", "attr_type": "categorical"},
            ],
            "entities": [
                {"name": "Berlin", "values": {"Population": 3.685}},
                {"name": "Paris", "values": {"Population": 2.16, "Mayor": "Anne Hidalgo"}},
                {"name": "Tokyo", "values": {}},
            ],
        }

    def test_basic(self):
        spec = from_partial_table(self._table())
        assert spec.n_entities == 3
        assert spec.n_attributes == 2
        assert spec.input_mode == InputMode.PARTIAL_TABLE

    def test_prefilled_values_loaded(self):
        spec = from_partial_table(self._table())
        berlin = next(e for e in spec.entities if e.name == "Berlin")
        assert berlin.get_cell("population").value == 3.685
        assert berlin.get_cell("mayor") is None  # not provided

    def test_missing_sentinels_treated_as_empty(self):
        t = self._table()
        t["entities"][0]["values"]["Mayor"] = "n/a"
        spec = from_partial_table(t)
        berlin = next(e for e in spec.entities if e.name == "Berlin")
        assert berlin.get_cell("mayor") is None

    def test_density_correct(self):
        spec = from_partial_table(self._table())
        # Berlin: 1 filled, Paris: 2 filled, Tokyo: 0 filled → 3/6 = 0.5
        assert spec.get_prefilled_density() == pytest.approx(0.5)

    def test_cells_to_fill(self):
        spec = from_partial_table(self._table())
        cells = spec.cells_to_fill()
        assert ("Berlin", "mayor") in cells
        assert ("Tokyo", "population") in cells
        assert ("Tokyo", "mayor") in cells
        assert ("Paris", "population") not in cells  # already filled
        assert ("Paris", "mayor") not in cells       # already filled

    def test_unknown_attribute_key_silently_dropped(self):
        """Keys not in schema are skipped without error in from_partial_table."""
        t = self._table()
        t["entities"][0]["values"]["UnknownAttr"] = "something"
        # validate_partial_table would catch this upstream, but normalizer silently drops
        # Since we call from_partial_table directly (bypassing validate_partial_table here
        # is not the contract — it IS called internally), this should raise.
        with pytest.raises(InputValidationError, match="unknown attributes"):
            from_partial_table(t)

    def test_duplicate_entity_raises(self):
        t = self._table()
        t["entities"].append({"name": "Berlin", "values": {}})
        with pytest.raises(InputValidationError, match="Duplicate entity"):
            from_partial_table(t)

    def test_table_title_override(self):
        spec = from_partial_table(self._table(), table_title="My Table")
        assert spec.table_title == "My Table"


class TestNormalize:
    def test_routes_partial_table(self):
        raw = {
            "table_title": "Cities",
            "partial_table": {
                "schema": [{"name": "Population"}],
                "entities": [{"name": "Berlin", "values": {}}],
            },
        }
        spec = normalize(raw)
        assert spec.input_mode == InputMode.PARTIAL_TABLE

    def test_routes_schema_entity_list(self):
        raw = {
            "schema": [{"name": "Population"}],
            "entities": ["Berlin", "Paris"],
        }
        spec = normalize(raw)
        assert spec.input_mode == InputMode.SCHEMA_ENTITY_LIST

    def test_unknown_mode_raises(self):
        with pytest.raises(InputValidationError, match="Cannot determine input mode"):
            normalize({"table_title": "Oops"})

    def test_title_from_dict(self):
        raw = {
            "table_title": "World Cities 2026",
            "schema": [{"name": "Population"}],
            "entities": ["Berlin"],
        }
        spec = normalize(raw)
        assert spec.table_title == "World Cities 2026"

    def test_partial_table_takes_priority_when_both_keys_present(self):
        """partial_table key takes routing priority over schema+entities."""
        raw = {
            "schema": [{"name": "Population"}],
            "entities": ["Berlin"],
            "partial_table": {
                "schema": [{"name": "Mayor"}],
                "entities": [{"name": "Paris", "values": {}}],
            },
        }
        spec = normalize(raw)
        assert spec.input_mode == InputMode.PARTIAL_TABLE
        assert spec.attribute_keys == ["mayor"]


# ===========================================================================
# json_loader.py
# ===========================================================================

class TestFromJsonFile:
    def _write_json(self, data: dict, suffix: str = ".json") -> Path:
        f = tempfile.NamedTemporaryFile(
            mode="w", suffix=suffix, delete=False, encoding="utf-8"
        )
        json.dump(data, f)
        f.close()
        return Path(f.name)

    def test_schema_entity_list_file(self):
        data = {
            "table_title": "Cities",
            "entity_type": "city",
            "schema": [{"name": "Population", "attr_type": "numerical"}],
            "entities": ["Berlin", "Paris"],
        }
        path = self._write_json(data)
        spec = from_json_file(path)
        assert spec.table_title == "Cities"
        assert spec.n_entities == 2

    def test_partial_table_file(self):
        data = {
            "table_title": "Cities",
            "partial_table": {
                "schema": [{"name": "Population", "attr_type": "numerical"}],
                "entities": [{"name": "Berlin", "values": {"Population": 3.685}}],
            },
        }
        path = self._write_json(data)
        spec = from_json_file(path)
        assert spec.input_mode == InputMode.PARTIAL_TABLE
        berlin = spec.entities[0]
        assert berlin.get_cell("population").value == 3.685

    def test_caller_title_overrides_file(self):
        data = {
            "table_title": "Old Title",
            "schema": [{"name": "Population"}],
            "entities": ["Berlin"],
        }
        path = self._write_json(data)
        spec = from_json_file(path, table_title="New Title")
        assert spec.table_title == "New Title"

    def test_caller_entity_type_overrides_file(self):
        data = {
            "entity_type": "old_type",
            "schema": [{"name": "Population"}],
            "entities": ["Berlin"],
        }
        path = self._write_json(data)
        spec = from_json_file(path, entity_type="city")
        assert spec.entity_type == "city"

    def test_missing_file_raises(self):
        with pytest.raises(InputValidationError, match="not found"):
            from_json_file("/tmp/does_not_exist_xyz.json")

    def test_invalid_json_raises(self):
        f = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        )
        f.write("{not valid json}")
        f.close()
        with pytest.raises(InputValidationError, match="Invalid JSON"):
            from_json_file(f.name)

    def test_json_array_root_raises(self):
        path = self._write_json([{"name": "Berlin"}])  # type: ignore[arg-type]
        # json.dump of a list still produces valid JSON, but not a dict
        f = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        )
        json.dump(["Berlin"], f)
        f.close()
        with pytest.raises(InputValidationError, match="top-level object"):
            from_json_file(f.name)

    def test_path_as_string(self):
        data = {
            "schema": [{"name": "Population"}],
            "entities": ["Berlin"],
        }
        path = self._write_json(data)
        spec = from_json_file(str(path))  # string, not Path
        assert spec.n_entities == 1