import os

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from DashAI.back.metrics.classification.accuracy import Accuracy
from DashAI.back.metrics.regression.r2 import R2

from dashai_tabicl.tabicl_models import TabICLClassifier, TabICLRegression

pytestmark = pytest.mark.weights


def test_classifier_downloads_and_predicts_breast_cancer(
    components_root, make_model, as_datasets, breast_cancer_frames, tmp_path
):
    features, target, labels = breast_cancer_frames
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.3, random_state=0, stratify=target
    )
    x_train, y_train = as_datasets(train_x, train_y, labels)
    x_test, y_test = as_datasets(test_x, test_y, labels)

    TabICLClassifier.download()
    model = make_model(TabICLClassifier)
    model.train(x_train, y_train)
    probabilities = model.predict(x_test)
    path = tmp_path / "run"
    model.save(str(path))
    loaded = TabICLClassifier.load(str(path))

    assert TabICLClassifier.checkpoint_path().stat().st_size == (
        TabICLClassifier.DOWNLOAD_SIZE_BYTES
    )
    assert probabilities.shape == (len(test_x), 2)
    assert Accuracy.score(model.prepare_output(y_test), probabilities) > 0.9
    np.testing.assert_array_equal(loaded.predict(x_test), probabilities)
    assert os.path.getsize(path) < TabICLClassifier.DOWNLOAD_SIZE_BYTES / 20


def test_regression_downloads_and_predicts_diabetes(
    components_root, make_model, as_datasets, diabetes_frames, tmp_path
):
    features, target = diabetes_frames
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.3, random_state=0
    )
    x_train, y_train = as_datasets(train_x, train_y)
    x_test, y_test = as_datasets(test_x, test_y)

    TabICLRegression.download()
    model = make_model(TabICLRegression)
    model.train(x_train, y_train)
    predictions = model.predict(x_test)
    path = tmp_path / "run"
    model.save(str(path))
    loaded = TabICLRegression.load(str(path))

    assert TabICLRegression.checkpoint_path().stat().st_size == (
        TabICLRegression.DOWNLOAD_SIZE_BYTES
    )
    assert predictions.shape == (len(test_x),)
    assert R2.score(y_test, predictions) > 0.3
    np.testing.assert_allclose(loaded.predict(x_test), predictions, rtol=1e-6)
    assert os.path.getsize(path) < TabICLRegression.DOWNLOAD_SIZE_BYTES / 20
