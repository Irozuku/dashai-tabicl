import pyarrow as pa
import pytest
import torch
from kink import di
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris

from DashAI.back.dataloaders.classes.dashai_dataset import to_dashai_dataset
from DashAI.back.types.categorical import Categorical
from DashAI.back.types.value_types import Float

from dashai_tabicl.tabicl_models import TabICLClassifier, TabICLRegression

_MISSING = object()

TINY_CONFIG = {
    "embed_dim": 16,
    "col_num_blocks": 1,
    "col_nhead": 2,
    "col_num_inds": 8,
    "row_num_blocks": 1,
    "row_nhead": 2,
    "row_num_cls": 2,
    "icl_num_blocks": 1,
    "icl_nhead": 2,
}


def _swap(key, value):
    old = di[key] if key in di else _MISSING
    di[key] = value
    return old


def _restore(key, old):
    if old is _MISSING:
        del di[key]
    else:
        di[key] = old


@pytest.fixture
def components_root(tmp_path):
    old = _swap("config", {"COMPONENT_PATH": str(tmp_path / "components")})
    yield tmp_path / "components"
    _restore("config", old)


@pytest.fixture
def swap_di():
    saved = {}

    def swap(key, value):
        if key not in saved:
            saved[key] = _swap(key, value)
        else:
            di[key] = value

    yield swap
    for key, old in saved.items():
        _restore(key, old)


def _write_tiny_checkpoint(path, max_classes):
    from tabicl._model.tabicl import TabICL

    torch.manual_seed(0)
    config = {"max_classes": max_classes, **TINY_CONFIG}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state_dict": TabICL(**config).state_dict()}, path)


@pytest.fixture
def tiny_weights(components_root):
    _write_tiny_checkpoint(TabICLClassifier.checkpoint_path(), 10)
    _write_tiny_checkpoint(TabICLRegression.checkpoint_path(), 0)
    return components_root


@pytest.fixture
def make_model():
    from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults

    def build(cls, **overrides):
        values = {
            name: value["fixed_value"] if isinstance(value, dict) else value
            for name, value in schema_placeholder_defaults(cls).items()
        }
        return cls(**{**values, "device": "CPU", **overrides})

    return build


@pytest.fixture
def as_datasets():
    def build(features, target, labels=None):
        x = to_dashai_dataset(
            features.reset_index(drop=True),
            types={column: Float(pa.float64()) for column in features.columns},
        )
        if labels is None:
            frame = target.astype(float).rename("target").to_frame()
            y_type = Float(pa.float64())
        else:
            frame = target.map(lambda code: labels[code]).rename("target").to_frame()
            y_type = Categorical(values=list(labels))
        y = to_dashai_dataset(frame.reset_index(drop=True), types={"target": y_type})
        return x, y

    return build


@pytest.fixture
def iris(as_datasets):
    bunch = load_iris(as_frame=True)
    return as_datasets(bunch.data, bunch.target, list(bunch.target_names))


@pytest.fixture
def diabetes(as_datasets):
    bunch = load_diabetes(as_frame=True)
    return as_datasets(bunch.data, bunch.target)


@pytest.fixture
def breast_cancer_frames():
    bunch = load_breast_cancer(as_frame=True)
    return bunch.data, bunch.target, list(bunch.target_names)


@pytest.fixture
def diabetes_frames():
    bunch = load_diabetes(as_frame=True)
    return bunch.data, bunch.target
