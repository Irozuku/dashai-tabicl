import shutil

import joblib
import numpy as np
import pytest
from kink import di

from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults

from dashai_tabicl.tabicl_models import TabICLClassifier, TabICLRegression

MODELS = [(TabICLClassifier, "iris"), (TabICLRegression, "diabetes")]


@pytest.fixture
def trained(tiny_weights, make_model, request):
    def train(cls, data):
        x, y = request.getfixturevalue(data)
        model = make_model(cls)
        model.train(x, y)
        return model, x

    return train


@pytest.mark.parametrize(("cls", "data"), MODELS)
def test_saved_run_reloads_with_equal_predictions(trained, tmp_path, cls, data):
    model, x = trained(cls, data)
    path = tmp_path / "run"

    model.save(str(path))
    loaded = cls.load(str(path))

    assert type(loaded) is cls
    np.testing.assert_array_equal(loaded.predict(x), model.predict(x))


@pytest.mark.parametrize(("cls", "data"), MODELS)
def test_saved_run_holds_no_weights_and_no_machine_paths(trained, tmp_path, cls, data):
    model, _ = trained(cls, data)
    path = tmp_path / "run"

    model.save(str(path))
    payload = joblib.load(path)

    assert payload["format_version"] == 1
    assert payload["class"] == cls.__name__
    assert "estimator" not in payload["state"]
    assert "x_data" not in payload["state"]
    assert {"model_", "model_path_", "device_"}.isdisjoint(payload["estimator_state"])


def test_run_moved_to_another_data_folder_reads_that_folders_weights(trained, tmp_path):
    model, x = trained(TabICLClassifier, "iris")
    path = tmp_path / "run"
    model.save(str(path))
    other_root = tmp_path / "other"
    shutil.copytree(di["config"]["COMPONENT_PATH"], other_root)
    shutil.rmtree(di["config"]["COMPONENT_PATH"])
    di["config"]["COMPONENT_PATH"] = str(other_root)

    loaded = TabICLClassifier.load(str(path))

    assert loaded.estimator.model_path == str(TabICLClassifier.checkpoint_path())
    assert loaded.estimator.model_path_ == TabICLClassifier.checkpoint_path()
    assert str(other_root) in loaded.estimator.model_path
    np.testing.assert_array_equal(loaded.predict(x), model.predict(x))


def test_run_needs_the_downloaded_weights_to_load(trained, tmp_path):
    model, _ = trained(TabICLRegression, "diabetes")
    path = tmp_path / "run"
    model.save(str(path))
    TabICLRegression.delete()

    with pytest.raises(ValueError, match="Download the TabICLRegression weights"):
        TabICLRegression.load(str(path))


def test_untrained_model_saves_and_loads_without_weights(
    components_root, make_model, tmp_path
):
    path = tmp_path / "run"
    make_model(TabICLClassifier, n_estimators=5).save(str(path))

    loaded = TabICLClassifier.load(str(path))

    assert loaded.estimator is None
    assert loaded.n_estimators == 5


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format_version": 2}, "Unknown TabICL run format 2"),
        (
            {"class": "TabICLClassifier"},
            "saved by TabICLClassifier, not TabICLRegression",
        ),
    ],
)
def test_unknown_run_files_are_refused(trained, tmp_path, change, message):
    model, _ = trained(TabICLRegression, "diabetes")
    path = tmp_path / "run"
    model.save(str(path))
    joblib.dump({**joblib.load(path), **change}, path)

    with pytest.raises(ValueError, match=message):
        TabICLRegression.load(str(path))


def test_run_reloads_through_an_instance_built_from_the_run_parameters(
    trained, tmp_path
):
    model, x = trained(TabICLClassifier, "iris")
    path = tmp_path / "run"
    model.save(str(path))
    parameters = {**schema_placeholder_defaults(TabICLClassifier), "device": "CPU"}

    loaded = TabICLClassifier(**parameters).load(str(path))

    np.testing.assert_array_equal(loaded.predict(x), model.predict(x))
