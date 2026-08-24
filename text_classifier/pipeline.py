"""Pipeline TF-IDF + LinearSVC para classificacao de texto."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


@dataclass
class TrainResult:
    """Resultado de um treino, com metricas no conjunto de teste."""

    pipeline: Pipeline
    accuracy: float
    macro_f1: float
    report: str
    n_train: int
    n_test: int

    def summary(self) -> str:
        return (
            f"treino={self.n_train} teste={self.n_test} "
            f"acuracia={self.accuracy:.4f} f1_macro={self.macro_f1:.4f}"
        )


def build_pipeline(
    *,
    ngram_max: int = 2,
    min_df: int = 1,
    C: float = 1.0,
    calibrated: bool = False,
    random_state: int = 42,
) -> Pipeline:
    """Monta o pipeline TF-IDF -> LinearSVC.

    Com `calibrated=True` o classificador e envolvido em
    `CalibratedClassifierCV`, o que habilita `predict_proba` ao custo de um
    treino mais lento (LinearSVC sozinho nao expoe probabilidades).
    """
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
        ngram_range=(1, ngram_max),
        min_df=min_df,
    )
    classifier: LinearSVC | CalibratedClassifierCV = LinearSVC(
        C=C, random_state=random_state
    )
    if calibrated:
        classifier = CalibratedClassifierCV(classifier, cv=3)

    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def train(
    frame: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    **pipeline_kwargs,
) -> TrainResult:
    """Treina o pipeline com split estratificado e devolve as metricas."""
    x_train, x_test, y_train, y_test = train_test_split(
        frame["text"].tolist(),
        frame["label"].tolist(),
        test_size=test_size,
        random_state=random_state,
        stratify=frame["label"].tolist(),
    )

    pipeline = build_pipeline(random_state=random_state, **pipeline_kwargs)
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    return TrainResult(
        pipeline=pipeline,
        accuracy=float(accuracy_score(y_test, predictions)),
        macro_f1=float(f1_score(y_test, predictions, average="macro")),
        report=classification_report(y_test, predictions, zero_division=0),
        n_train=len(x_train),
        n_test=len(x_test),
    )


def evaluate(frame: pd.DataFrame, *, folds: int = 5, **pipeline_kwargs) -> dict:
    """Roda validacao cruzada estratificada e devolve as metricas por fold."""
    pipeline = build_pipeline(**pipeline_kwargs)
    scores = cross_val_score(
        pipeline,
        frame["text"].tolist(),
        frame["label"].tolist(),
        cv=folds,
        scoring="f1_macro",
    )
    return {
        "folds": folds,
        "f1_macro_por_fold": [round(float(score), 4) for score in scores],
        "f1_macro_medio": round(float(scores.mean()), 4),
        "desvio_padrao": round(float(scores.std()), 4),
    }


def save_model(pipeline: Pipeline, path: str | Path) -> Path:
    """Serializa o pipeline treinado com joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_model(path: str | Path) -> Pipeline:
    """Carrega um pipeline salvo por `save_model`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Modelo nao encontrado em {path}. Rode `python -m text_classifier.cli train` antes."
        )
    return joblib.load(path)


def top_features(pipeline: Pipeline, *, k: int = 10) -> dict[str, list[str]]:
    """Lista os termos de maior peso por classe (apenas para LinearSVC puro)."""
    classifier = pipeline.named_steps["clf"]
    if not isinstance(classifier, LinearSVC):
        raise TypeError(
            "top_features so funciona com LinearSVC sem calibracao "
            "(treine com calibrated=False)."
        )

    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    coefficients = classifier.coef_
    classes = list(classifier.classes_)

    if coefficients.shape[0] == 1:
        # Caso binario: uma unica linha de coeficientes separa as duas classes.
        order = coefficients[0].argsort()
        return {
            str(classes[0]): [str(names[i]) for i in order[:k]],
            str(classes[1]): [str(names[i]) for i in order[::-1][:k]],
        }

    return {
        str(label): [str(names[i]) for i in coefficients[index].argsort()[::-1][:k]]
        for index, label in enumerate(classes)
    }
