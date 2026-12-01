from importlib.metadata import entry_points

from DashAI.back.dependencies.registry.component_registry import ComponentRegistry
from DashAI.back.tasks.regression_task import RegressionTask
from DashAI.back.tasks.tabular_classification_task import TabularClassificationTask

from dashai_tabicl import tabicl_models
from dashai_tabicl.tabicl_models import TabICLClassifier, TabICLRegression

PACKAGE = "dashai_tabicl"
MODELS = {
    TabICLClassifier: "TabularClassificationTask",
    TabICLRegression: "RegressionTask",
}
MODEL_NAMES = {cls.__name__ for cls in MODELS}
MIXIN_NAMES = {"TabICLWeights", "TabICLEstimator"}


def plugin_entry_points():
    return [
        point
        for point in entry_points(group="dashai.plugins")
        if point.value.startswith(f"{PACKAGE}.")
    ]


def test_entry_points_are_exactly_the_two_models():
    points = plugin_entry_points()
    assert {point.name for point in points} == MODEL_NAMES
    assert len(points) == len(MODELS)


def test_each_entry_point_loads_its_class():
    for point in plugin_entry_points():
        loaded = point.load()
        assert loaded.__name__ == point.name
        assert loaded is getattr(tabicl_models, point.name)


def test_startup_discovery_lists_each_model_once_and_no_mixin(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.initial_components import get_initial_components

    names = [component.__name__ for component in get_initial_components()]

    for name in MODEL_NAMES:
        assert names.count(name) == 1
    assert not MIXIN_NAMES & set(names)


def test_get_available_plugins_lists_each_model_once(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.plugins.utils import get_available_plugins

    plugins = [
        cls for cls in get_available_plugins() if cls.__module__.startswith(PACKAGE)
    ]

    assert sorted(cls.__name__ for cls in plugins) == sorted(MODEL_NAMES)


def test_models_register_as_downloadable_models_of_their_task(components_root):
    registry = ComponentRegistry(
        initial_components=[TabularClassificationTask, RegressionTask, *MODELS]
    )

    for cls, task in MODELS.items():
        entry = registry[cls.__name__]
        assert entry["type"] == "Model"
        related = {
            item["name"] for item in registry.get_related_components(cls.__name__)
        }
        assert related == {task}
        assert entry["metadata"]["requires_download"] is True
        assert entry["metadata"]["download_size_bytes"] == cls.DOWNLOAD_SIZE_BYTES
        assert entry["downloaded"] is False


def test_regression_stays_out_of_the_sklearn_regressor_children(components_root):
    registry = ComponentRegistry(initial_components=[RegressionTask, *MODELS])

    children = registry.get_child_components("SklearnLikeRegressor", recursive=True)

    assert TabICLRegression.__name__ not in {child["name"] for child in children}
