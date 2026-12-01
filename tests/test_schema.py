import pytest
from pydantic import ValidationError

from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults
from DashAI.back.models.utils import DEVICE_ENUM, DEVICE_PLACEHOLDER

from dashai_tabicl.tabicl_models import TabICLClassifier, TabICLRegression

CLASSIFIER_DEFAULTS = {
    "n_estimators": 8,
    "softmax_temperature": 0.9,
    "average_logits": True,
    "outlier_threshold": 4.0,
    "batch_size": 8,
    "random_state": 42,
}
REGRESSION_DEFAULTS = {
    "n_estimators": 8,
    "outlier_threshold": 4.0,
    "batch_size": 8,
    "random_state": 42,
}
SEARCH_RANGES = {
    "n_estimators": (4, 16),
    "softmax_temperature": (0.5, 1.5),
}
MODELS = [
    (TabICLClassifier, CLASSIFIER_DEFAULTS),
    (TabICLRegression, REGRESSION_DEFAULTS),
]


def fixed(value):
    return value["fixed_value"] if isinstance(value, dict) else value


@pytest.mark.parametrize(("cls", "defaults"), MODELS)
def test_placeholders_are_the_library_defaults_in_order(cls, defaults):
    placeholders = schema_placeholder_defaults(cls)

    assert list(placeholders) == [*defaults, "device"]
    assert {name: fixed(value) for name, value in placeholders.items()} == {
        **defaults,
        "device": DEVICE_PLACEHOLDER,
    }


@pytest.mark.parametrize("cls", [TabICLClassifier, TabICLRegression])
def test_placeholder_defaults_validate(cls):
    values = cls.SCHEMA.model_validate(schema_placeholder_defaults(cls))

    assert values.device == DEVICE_PLACEHOLDER


@pytest.mark.parametrize(("cls", "defaults"), MODELS)
def test_only_the_ensemble_size_and_temperature_are_searchable(cls, defaults):
    properties = cls.get_schema()["properties"]

    searchable = {
        name: (prop["placeholder"]["lower_bound"], prop["placeholder"]["upper_bound"])
        for name, prop in properties.items()
        if isinstance(prop["placeholder"], dict)
    }

    assert searchable == {
        name: bounds for name, bounds in SEARCH_RANGES.items() if name in defaults
    }


@pytest.mark.parametrize("cls", [TabICLClassifier, TabICLRegression])
def test_device_offers_the_dashai_devices(cls):
    device = cls.get_schema()["properties"]["device"]

    assert device["enum"] == DEVICE_ENUM
    assert device["placeholder"] == DEVICE_PLACEHOLDER


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_estimators", 0),
        ("n_estimators", 33),
        ("softmax_temperature", 0.0),
        ("softmax_temperature", 2.01),
        ("outlier_threshold", 0.0),
        ("outlier_threshold", 20.01),
        ("batch_size", 0),
        ("batch_size", 65),
        ("random_state", -1),
        ("device", "TPU"),
    ],
)
def test_values_past_the_bounds_are_rejected(field, value):
    values = {**schema_placeholder_defaults(TabICLClassifier), field: value}

    with pytest.raises(ValidationError):
        TabICLClassifier.SCHEMA.model_validate(values)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_estimators", 1),
        ("n_estimators", 32),
        ("softmax_temperature", 2.0),
        ("outlier_threshold", 20.0),
        ("batch_size", 1),
        ("batch_size", 64),
        ("random_state", 0),
        ("average_logits", False),
        ("device", "CPU"),
    ],
)
def test_values_on_the_bounds_are_accepted(field, value):
    values = {**schema_placeholder_defaults(TabICLClassifier), field: value}

    validated = getattr(TabICLClassifier.SCHEMA.model_validate(values), field)

    assert getattr(validated, "fixed_value", validated) == value
