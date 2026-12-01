from pathlib import Path

import pytest

from DashAI.back.models.utils import DEVICE_PLACEHOLDER

from dashai_tabicl.tabicl_models import TabICLClassifier, TabICLRegression

README = Path(__file__).resolve().parents[1] / "README.md"
MODELS = [TabICLClassifier, TabICLRegression]
TYPES = {"integer": "integer", "number": "float"}
DEVICE_ROW = [
    "choice",
    "first detected GPU, else CPU",
    "`CPU` or a detected GPU",
    "Device the model runs on.",
]


def section(title, level="##"):
    text = README.read_text(encoding="utf-8")
    return text.split(f"\n{level} {title}\n", 1)[1].split(f"\n{level} ", 1)[0]


def parameter_rows(cls):
    rows = {}
    for line in section(cls.__name__, "###").splitlines():
        if line.startswith("| `"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            rows[cells[0].strip("`")] = cells[1:]
    return rows


def number(value):
    return str(int(value)) if float(value).is_integer() else str(value)


def allowed_range(prop):
    if "exclusiveMinimum" in prop:
        lower = f"greater than {number(prop['exclusiveMinimum'])}"
        return f"{lower}, at most {number(prop['maximum'])}"
    if "maximum" in prop:
        return f"{number(prop['minimum'])} to {number(prop['maximum'])}"
    return f"at least {number(prop['minimum'])}"


def expected_row(prop):
    placeholder = prop["placeholder"]
    default = (
        placeholder["fixed_value"] if isinstance(placeholder, dict) else placeholder
    )
    if prop["type"] == "boolean":
        return ["boolean", str(default).lower(), "true or false"]
    return [TYPES[prop["type"]], number(default), allowed_range(prop)]


@pytest.mark.parametrize("cls", MODELS)
def test_parameter_table_lists_the_schema_fields_in_order(cls):
    assert list(parameter_rows(cls)) == list(cls.get_schema()["properties"])


@pytest.mark.parametrize("cls", MODELS)
def test_parameter_table_matches_the_schema(cls):
    rows = parameter_rows(cls)
    for name, prop in cls.get_schema()["properties"].items():
        if name == "device":
            assert prop["placeholder"] == DEVICE_PLACEHOLDER
            assert rows[name] == DEVICE_ROW
        else:
            assert rows[name][:3] == expected_row(prop), name
        assert prop["description"].en.startswith(rows[name][3]), name


@pytest.mark.parametrize("cls", MODELS)
def test_parameter_section_states_the_search_ranges(cls):
    text = " ".join(section(cls.__name__, "###").split())
    for name, prop in cls.get_schema()["properties"].items():
        if isinstance(prop["placeholder"], dict):
            low = number(prop["placeholder"]["lower_bound"])
            high = number(prop["placeholder"]["upper_bound"])
            assert f"`{name}` from {low} to {high}" in text, name


def test_owner_sections_keep_their_order():
    text = README.read_text(encoding="utf-8")
    titles = [line for line in text.splitlines() if line.startswith("## ")]
    owned = [t for t in titles if t in ("## References", "## Parameters", "## License")]
    assert owned == ["## References", "## Parameters", "## License"]
    assert titles[-1] == "## License"
