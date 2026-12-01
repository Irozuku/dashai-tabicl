from pathlib import Path
from typing import Any

from DashAI.back.converters.hugging_face.pretrained_tool import (
    device_field,
    torch_device,
)
from DashAI.back.core.schema_fields import (
    BaseSchema,
    bool_field,
    float_field,
    int_field,
    schema_field,
    search_space,
)
from DashAI.back.core.utils import MultilingualString
from DashAI.back.dependencies.downloads.downloadable import HFDownloadableMixin
from DashAI.back.models.regression_model import RegressionModel
from DashAI.back.models.scikit_learn.sklearn_like_classifier import (
    SklearnLikeClassifier,
)
from DashAI.back.models.scikit_learn.sklearn_like_model import SklearnLikeModel
from DashAI.back.models.tabular_classification_model import (
    TabularClassificationModel,
)

REPO_ID = "jingang/TabICL"
FORMAT_VERSION = 1


def n_estimators_field() -> Any:
    """Return the field for the number of ensemble members.

    Returns
    -------
    Any
        An optimizable integer field.
    """
    return search_space(
        int_field(ge=1, le=32),
        fixed=8,
        low=4,
        high=16,
        description=MultilingualString(
            en=(
                "Number of ensemble members averaged for each prediction. Each "
                "member sees the data with another column order and "
                "normalization; more members are more accurate but slower."
            ),
            es=(
                "Número de miembros del ensamble que se promedian en cada "
                "predicción. Cada miembro ve los datos con otro orden de "
                "columnas y otra normalización; más miembros son más precisos "
                "pero más lentos."
            ),
            pt=(
                "Número de membros do ensemble cuja média forma cada previsão. "
                "Cada membro vê os dados com outra ordem de colunas e outra "
                "normalização; mais membros são mais precisos, porém mais lentos."
            ),
            de=(
                "Anzahl der Ensemblemitglieder, deren Vorhersagen gemittelt "
                "werden. Jedes Mitglied sieht die Daten mit anderer "
                "Spaltenreihenfolge und Normalisierung; mehr Mitglieder sind "
                "genauer, aber langsamer."
            ),
            zh=(
                "每次预测时取平均的集成成员数量。每个成员以不同的列顺序和归一化"
                "方式查看数据；成员越多越准确，但速度越慢。"
            ),
        ),
        alias=MultilingualString(
            en="Ensemble size",
            es="Tamaño del ensamble",
            pt="Tamanho do ensemble",
            de="Ensemblegröße",
            zh="集成规模",
        ),
    )


def softmax_temperature_field() -> Any:
    """Return the field for the softmax temperature.

    Returns
    -------
    Any
        An optimizable float field.
    """
    return search_space(
        float_field(gt=0.0, le=2.0),
        fixed=0.9,
        low=0.5,
        high=1.5,
        description=MultilingualString(
            en=(
                "Temperature that divides the logits before the softmax. Lower "
                "values give sharper, more confident probabilities; higher "
                "values give softer ones."
            ),
            es=(
                "Temperatura que divide los logits antes del softmax. Valores "
                "bajos dan probabilidades más marcadas y seguras; valores "
                "altos, más suaves."
            ),
            pt=(
                "Temperatura que divide os logits antes do softmax. Valores "
                "menores dão probabilidades mais nítidas e confiantes; valores "
                "maiores, mais suaves."
            ),
            de=(
                "Temperatur, durch die die Logits vor dem Softmax geteilt "
                "werden. Kleinere Werte ergeben schärfere, sicherere "
                "Wahrscheinlichkeiten, größere Werte weichere."
            ),
            zh=(
                "在 softmax 之前用于除以 logits 的温度。"
                "值越小概率越尖锐、越自信；值越大概率越平滑。"
            ),
        ),
        alias=MultilingualString(
            en="Softmax temperature",
            es="Temperatura del softmax",
            pt="Temperatura do softmax",
            de="Softmax Temperatur",
            zh="Softmax 温度",
        ),
    )


def average_logits_field() -> Any:
    """Return the field that chooses between averaging logits or probabilities.

    Returns
    -------
    Any
        A boolean field.
    """
    return schema_field(
        bool_field(),
        True,
        description=MultilingualString(
            en=(
                "Average the logits of the ensemble members instead of their "
                "probabilities. Averaging logits usually gives better "
                "calibrated probabilities."
            ),
            es=(
                "Promedia los logits de los miembros del ensamble en vez de sus "
                "probabilidades. Promediar logits suele dar probabilidades "
                "mejor calibradas."
            ),
            pt=(
                "Calcula a média dos logits dos membros do ensemble em vez das "
                "probabilidades. A média dos logits costuma dar probabilidades "
                "mais bem calibradas."
            ),
            de=(
                "Mittelt die Logits der Ensemblemitglieder statt ihrer "
                "Wahrscheinlichkeiten. Gemittelte Logits ergeben meist besser "
                "kalibrierte Wahrscheinlichkeiten."
            ),
            zh=(
                "对集成成员的 logits 而不是概率取平均。"
                "对 logits 取平均通常得到校准更好的概率。"
            ),
        ),
        alias=MultilingualString(
            en="Average logits",
            es="Promediar logits",
            pt="Média dos logits",
            de="Logits mitteln",
            zh="平均 logits",
        ),
    )


def outlier_threshold_field() -> Any:
    """Return the field for the outlier clipping threshold.

    Returns
    -------
    Any
        A float field.
    """
    return schema_field(
        float_field(gt=0.0, le=20.0),
        4.0,
        description=MultilingualString(
            en=(
                "Z score above which a feature value counts as an outlier and "
                "is clipped before inference."
            ),
            es=(
                "Puntaje z sobre el cual el valor de una característica se "
                "considera atípico y se recorta antes de la inferencia."
            ),
            pt=(
                "Escore z acima do qual o valor de um atributo é considerado "
                "atípico e é cortado antes da inferência."
            ),
            de=(
                "Z Wert, ab dem ein Merkmalswert als Ausreißer gilt und vor der "
                "Inferenz begrenzt wird."
            ),
            zh="特征值的 z 分数超过该阈值即视为离群值，并在推理前被截断。",
        ),
        alias=MultilingualString(
            en="Outlier threshold",
            es="Umbral de atípicos",
            pt="Limite de atípicos",
            de="Ausreißerschwelle",
            zh="离群值阈值",
        ),
    )


def batch_size_field() -> Any:
    """Return the field for the number of ensemble members run together.

    Returns
    -------
    Any
        An integer field.
    """
    return schema_field(
        int_field(ge=1, le=64),
        8,
        description=MultilingualString(
            en=(
                "Number of ensemble members processed together. Lower values "
                "use less memory but may be slower."
            ),
            es=(
                "Número de miembros del ensamble que se procesan juntos. "
                "Valores bajos usan menos memoria, pero pueden ser más lentos."
            ),
            pt=(
                "Número de membros do ensemble processados juntos. Valores "
                "menores usam menos memória, mas podem ser mais lentos."
            ),
            de=(
                "Anzahl der gemeinsam verarbeiteten Ensemblemitglieder. "
                "Kleinere Werte brauchen weniger Speicher, können aber "
                "langsamer sein."
            ),
            zh="一起处理的集成成员数量。值越小占用内存越少，但可能更慢。",
        ),
        alias=MultilingualString(
            en="Batch size",
            es="Tamaño de lote",
            pt="Tamanho do lote",
            de="Batchgröße",
            zh="批大小",
        ),
    )


def random_state_field() -> Any:
    """Return the field for the seed of the ensemble shuffles.

    Returns
    -------
    Any
        An integer field.
    """
    return schema_field(
        int_field(ge=0),
        42,
        description=MultilingualString(
            en=(
                "Seed for the shuffles that build the ensemble members, so "
                "predictions can be repeated."
            ),
            es=(
                "Semilla de las permutaciones que forman los miembros del "
                "ensamble, para poder repetir las predicciones."
            ),
            pt=(
                "Semente das permutações que formam os membros do ensemble, "
                "para que as previsões possam ser repetidas."
            ),
            de=(
                "Startwert für die Permutationen, aus denen die "
                "Ensemblemitglieder entstehen, damit Vorhersagen wiederholbar "
                "sind."
            ),
            zh="构建集成成员时所用打乱操作的随机种子，使预测可以复现。",
        ),
        alias=MultilingualString(
            en="Random state",
            es="Semilla aleatoria",
            pt="Semente aleatória",
            de="Zufallsstartwert",
            zh="随机种子",
        ),
    )


class TabICLClassifierSchema(BaseSchema):
    """Inference settings of the TabICLv2 classifier."""

    n_estimators: n_estimators_field()
    softmax_temperature: softmax_temperature_field()
    average_logits: average_logits_field()
    outlier_threshold: outlier_threshold_field()
    batch_size: batch_size_field()
    random_state: random_state_field()
    device: device_field()


class TabICLRegressionSchema(BaseSchema):
    """Inference settings of the TabICLv2 regressor."""

    n_estimators: n_estimators_field()
    outlier_threshold: outlier_threshold_field()
    batch_size: batch_size_field()
    random_state: random_state_field()
    device: device_field()


class TabICLWeights(HFDownloadableMixin):
    """Downloads one TabICL checkpoint and saves runs without the weights."""

    CHECKPOINT: str = ""

    @classmethod
    def hf_repos(cls) -> list[tuple[str, str, list[str]]]:
        """Return the checkpoint file this component downloads.

        Returns
        -------
        list of tuple
            One ``(repo_id, repo_type, allow_patterns)`` entry that fetches
            only ``CHECKPOINT`` from the TabICL repository.
        """
        return [(REPO_ID, "model", [cls.CHECKPOINT])]

    @classmethod
    def checkpoint_path(cls) -> Path:
        """Return where the downloaded checkpoint lives.

        Returns
        -------
        pathlib.Path
            ``<COMPONENT_PATH>/<ClassName>/TabICL/<CHECKPOINT>``.
        """
        return cls._repo_dir(REPO_ID) / cls.CHECKPOINT

    def save(self, filename: str) -> None:
        """Write the fitted model to disk without the TabICL weights.

        Parameters
        ----------
        filename : str
            Destination file path.
        """
        import joblib

        state = self.__getstate__()
        estimator = state.pop("estimator", None)
        joblib.dump(
            {
                "format_version": FORMAT_VERSION,
                "class": type(self).__name__,
                "state": state,
                "estimator_state": (
                    None if estimator is None else estimator.__getstate__()
                ),
            },
            filename,
        )

    @classmethod
    def load(cls, filename: str) -> "TabICLWeights":
        """Read a model written by :meth:`save` and reload its weights.

        Parameters
        ----------
        filename : str
            Path of a file written by :meth:`save`.

        Returns
        -------
        TabICLWeights
            The restored model, ready to predict on the chosen device.

        Raises
        ------
        ValueError
            If the file has an unknown format, was saved by another class, or
            the weights of this component are not downloaded.
        """
        import joblib

        payload = joblib.load(filename)
        if payload.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"Unknown TabICL run format {payload.get('format_version')}."
            )
        if payload.get("class") != cls.__name__:
            raise ValueError(
                f"This run was saved by {payload.get('class')}, not {cls.__name__}."
            )
        model = cls.__new__(cls)
        model.__dict__.update(payload["state"])
        model.estimator = None
        if payload["estimator_state"] is not None:
            if not cls.is_downloaded():
                raise ValueError(
                    f"Download the {cls.__name__} weights before using this run."
                )
            state = dict(payload["estimator_state"])
            state["model_path"] = str(cls.checkpoint_path())
            state["allow_auto_download"] = False
            state["device"] = torch_device(model.device)
            estimator_class = model.estimator_class()
            estimator = estimator_class.__new__(estimator_class)
            estimator.__setstate__(state)
            model.estimator = estimator
        return model


class TabICLEstimator:
    """Builds the TabICL estimator from the model's current attributes.

    It goes last in the bases of every model, so ``SklearnLikeModel.train``
    reaches ``fit`` and the DashAI ``predict`` runs before this one. The
    estimator is built in ``fit`` because the optimizer sets trial values as
    attributes and trains again.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Keep every schema value as an attribute.

        Parameters
        ----------
        **kwargs : Any
            The schema values of the model.
        """
        for name, value in kwargs.items():
            setattr(self, name, value)
        self.estimator = None

    def estimator_class(self) -> type:
        """Return the TabICL estimator class this model wraps.

        Returns
        -------
        type
            A ``tabicl`` scikit-learn estimator class.
        """
        raise NotImplementedError

    def estimator_params(self) -> dict[str, Any]:
        """Return the keyword arguments of the TabICL estimator.

        Returns
        -------
        dict
            The schema values plus the local checkpoint, no automatic
            download, no KV cache and the torch device of ``device``.
        """
        params = {
            name: getattr(self, name)
            for name in self.SCHEMA.model_fields
            if name != "device"
        }
        params.update(
            model_path=str(self.checkpoint_path()),
            allow_auto_download=False,
            checkpoint_version=self.CHECKPOINT,
            kv_cache=False,
            device=torch_device(self.device),
        )
        return params

    def fit(self, x: Any, y: Any) -> "TabICLEstimator":
        """Build a new TabICL estimator and give it the training rows.

        Parameters
        ----------
        x : array like
            Encoded feature matrix.
        y : array like
            Encoded target values.

        Returns
        -------
        TabICLEstimator
            This model.
        """
        import numpy as np

        self.estimator = self.estimator_class()(**self.estimator_params())
        self.estimator.fit(np.asarray(x, dtype=float), np.asarray(y))
        return self

    def predict(self, x: Any) -> Any:
        """Predict with the fitted TabICL estimator.

        Parameters
        ----------
        x : array like
            Encoded feature matrix.

        Returns
        -------
        numpy.ndarray
            Predicted values.
        """
        import numpy as np

        return self.estimator.predict(np.asarray(x, dtype=float))

    def predict_proba(self, x: Any) -> Any:
        """Predict class probabilities with the fitted TabICL estimator.

        Parameters
        ----------
        x : array like
            Encoded feature matrix.

        Returns
        -------
        numpy.ndarray
            One row of class probabilities per sample.
        """
        import numpy as np

        return self.estimator.predict_proba(np.asarray(x, dtype=float))


class TabICLClassifier(
    TabICLWeights, TabularClassificationModel, SklearnLikeClassifier, TabICLEstimator
):
    """TabICLv2 in context learning for tabular classification."""

    SCHEMA = TabICLClassifierSchema
    CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
    DOWNLOAD_SIZE_BYTES = 110368038
    DISPLAY_NAME = MultilingualString(
        en="TabICLv2 classifier",
        es="Clasificador TabICLv2",
        pt="Classificador TabICLv2",
        de="TabICLv2 Klassifikator",
        zh="TabICLv2 分类器",
    )
    DESCRIPTION = MultilingualString(
        en=(
            "Pretrained tabular foundation model: it reads the training rows as "
            "context and predicts in one pass, without training. Best for 300 to "
            "100,000 rows. Download of about 110 MB."
        ),
        es=(
            "Modelo fundacional tabular preentrenado: lee las filas de "
            "entrenamiento como contexto y predice en una pasada, sin entrenar. "
            "Ideal para 300 a 100.000 filas. Descarga de unos 110 MB."
        ),
        pt=(
            "Modelo de fundação tabular pré-treinado: lê as linhas de treino "
            "como contexto e prevê em uma passada, sem treinar. Ideal para 300 a "
            "100.000 linhas. Download de cerca de 110 MB."
        ),
        de=(
            "Vortrainiertes tabellarisches Foundation Model: Es liest die "
            "Trainingszeilen als Kontext und sagt in einem Durchlauf vorher, "
            "ohne Training. Am besten für 300 bis 100.000 Zeilen. Download von "
            "etwa 110 MB."
        ),
        zh=(
            "预训练的表格基础模型：将训练行作为上下文读取，一次前向即可预测，无需训练。"
            "最适合 300 到 100,000 行。下载约 110 MB。"
        ),
    )
    COLOR = "#00897B"
    ICON = "Psychology"

    def estimator_class(self) -> type:
        """Return ``tabicl.TabICLClassifier``.

        Returns
        -------
        type
            The TabICL classifier class.
        """
        from tabicl import TabICLClassifier as _TabICLClassifier

        return _TabICLClassifier


class TabICLRegression(
    TabICLWeights, RegressionModel, SklearnLikeModel, TabICLEstimator
):
    """TabICLv2 in context learning for tabular regression."""

    SCHEMA = TabICLRegressionSchema
    CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"
    DOWNLOAD_SIZE_BYTES = 114324594
    DISPLAY_NAME = MultilingualString(
        en="TabICLv2 regression",
        es="Regresión TabICLv2",
        pt="Regressão TabICLv2",
        de="TabICLv2 Regression",
        zh="TabICLv2 回归",
    )
    DESCRIPTION = MultilingualString(
        en=(
            "Pretrained tabular foundation model for numeric targets: it reads "
            "the training rows as context and predicts in one pass, without "
            "training. Best for 300 to 100,000 rows. Download of about 114 MB."
        ),
        es=(
            "Modelo fundacional tabular preentrenado para objetivos numéricos: "
            "lee las filas de entrenamiento como contexto y predice en una "
            "pasada, sin entrenar. Ideal para 300 a 100.000 filas. Descarga de "
            "unos 114 MB."
        ),
        pt=(
            "Modelo de fundação tabular pré-treinado para alvos numéricos: lê as "
            "linhas de treino como contexto e prevê em uma passada, sem treinar. "
            "Ideal para 300 a 100.000 linhas. Download de cerca de 114 MB."
        ),
        de=(
            "Vortrainiertes tabellarisches Foundation Model für numerische "
            "Zielwerte: Es liest die Trainingszeilen als Kontext und sagt in "
            "einem Durchlauf vorher, ohne Training. Am besten für 300 bis "
            "100.000 Zeilen. Download von etwa 114 MB."
        ),
        zh=(
            "用于数值目标的预训练表格基础模型：将训练行作为上下文读取，一次前向即可预测，"
            "无需训练。最适合 300 到 100,000 行。下载约 114 MB。"
        ),
    )
    COLOR = "#00897B"
    ICON = "Psychology"

    def estimator_class(self) -> type:
        """Return ``tabicl.TabICLRegressor``.

        Returns
        -------
        type
            The TabICL regressor class.
        """
        from tabicl import TabICLRegressor as _TabICLRegressor

        return _TabICLRegressor
