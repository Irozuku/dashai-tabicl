import numpy as np
import pytest
from tabicl._sklearn import classifier as tabicl_classifier

from DashAI.back.converters.hugging_face import pretrained_tool
from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults
from DashAI.back.dependencies.registry.component_registry import ComponentRegistry
from DashAI.back.models.model_factory import ModelFactory
from DashAI.back.tasks.tabular_classification_task import TabularClassificationTask

from dashai_tabicl.tabicl_models import TabICLClassifier, TabICLRegression

CLASSIFIER_VALUES = {
    "n_estimators": 3,
    "softmax_temperature": 1.1,
    "average_logits": False,
    "outlier_threshold": 5.0,
    "batch_size": 2,
    "random_state": 7,
}
REGRESSION_VALUES = {
    "n_estimators": 3,
    "outlier_threshold": 5.0,
    "batch_size": 2,
    "random_state": 7,
}


def test_classifier_predicts_one_probability_row_per_sample(
    tiny_weights, make_model, iris
):
    x, y = iris
    model = make_model(TabICLClassifier)

    model.train(x, y)
    probabilities = model.predict(x)

    assert probabilities.shape == (150, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5)


def test_regression_predicts_one_finite_value_per_sample(
    tiny_weights, make_model, diabetes
):
    x, y = diabetes
    model = make_model(TabICLRegression)

    model.train(x, y)
    predictions = model.predict(x)

    assert predictions.shape == (442,)
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize(
    ("cls", "data", "values"),
    [
        (TabICLClassifier, "iris", CLASSIFIER_VALUES),
        (TabICLRegression, "diabetes", REGRESSION_VALUES),
    ],
)
def test_estimator_gets_the_form_values_and_the_local_checkpoint(
    tiny_weights, make_model, request, cls, data, values
):
    x, y = request.getfixturevalue(data)
    model = make_model(cls, **values)

    model.train(x, y)

    params = model.estimator.get_params()
    assert {name: params[name] for name in values} == values
    assert params["model_path"] == str(cls.checkpoint_path())
    assert params["checkpoint_version"] == cls.CHECKPOINT
    assert params["allow_auto_download"] is False
    assert params["kv_cache"] is False
    assert params["device"] == "cpu"


def test_retraining_uses_the_values_the_optimizer_set(tiny_weights, make_model, iris):
    x, y = iris
    model = make_model(TabICLClassifier)
    model.train(x, y)
    first = model.estimator

    model.n_estimators = 3
    model.train(x, y)

    assert model.estimator is not first
    assert model.estimator.n_estimators == 3


def test_model_factory_builds_the_classifier_from_the_form_payload(
    tiny_weights, swap_di, iris
):
    swap_di(
        "component_registry",
        ComponentRegistry(
            initial_components=[TabularClassificationTask, TabICLClassifier]
        ),
    )
    payload = {**schema_placeholder_defaults(TabICLClassifier), "device": "CPU"}
    payload["n_estimators"] = {**payload["n_estimators"], "optimize": True}
    x, y = iris

    factory = ModelFactory(TabICLClassifier, payload)
    factory.model.train(x, y)

    assert factory.model.estimator.n_estimators == 8
    assert factory.model.estimator.softmax_temperature == 0.9
    assert [
        (key, space, dtype) for _, key, space, dtype in factory.optimizable_parameters
    ] == [("n_estimators", (4, 16), "integer")]


def test_training_without_downloaded_weights_never_downloads(
    components_root, make_model, monkeypatch, iris
):
    downloads = []

    def hf_hub_download(**kwargs):
        downloads.append(kwargs)
        raise RuntimeError("network")

    monkeypatch.setattr(tabicl_classifier, "hf_hub_download", hf_hub_download)
    x, y = iris
    model = make_model(TabICLClassifier)

    with pytest.raises(ValueError, match="automatic download is disabled"):
        model.train(x, y)

    assert downloads == []
    assert not TabICLClassifier.checkpoint_path().exists()


@pytest.mark.parametrize(
    ("label", "index", "device"), [("CPU", -1, "cpu"), ("GPU 1: fake", 1, "cuda:1")]
)
def test_device_label_selects_the_torch_device(
    components_root, make_model, monkeypatch, label, index, device
):
    monkeypatch.setitem(pretrained_tool.DEVICE_TO_IDX, label, index)
    model = make_model(TabICLRegression, device=label)

    assert model.estimator_params()["device"] == device
