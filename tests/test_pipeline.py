"""Testes do pipeline de classificacao."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from text_classifier import build_pipeline, load_dataset, load_model, save_model, train
from text_classifier.data import class_distribution
from text_classifier.pipeline import evaluate, top_features

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


def test_dataset_carrega_e_esta_balanceado(frame: pd.DataFrame) -> None:
    assert len(frame) > 50
    distribution = class_distribution(frame)
    assert set(distribution) == {"positivo", "negativo"}
    menor, maior = min(distribution.values()), max(distribution.values())
    assert maior / menor < 1.5


def test_load_dataset_reclama_de_arquivo_ausente(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nao-existe.csv")


def test_load_dataset_reclama_de_coluna_faltando(tmp_path: Path) -> None:
    path = tmp_path / "ruim.csv"
    pd.DataFrame({"texto": ["a"], "classe": ["b"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Colunas obrigatorias"):
        load_dataset(path)


def test_treino_atinge_acuracia_razoavel(frame: pd.DataFrame) -> None:
    result = train(frame, random_state=0)
    assert result.n_train + result.n_test == len(frame)
    assert result.accuracy > 0.85
    assert result.macro_f1 > 0.85


def test_predicoes_seguem_o_sentimento(frame: pd.DataFrame) -> None:
    result = train(frame, random_state=0)
    positivos = result.pipeline.predict(
        ["produto excelente, chegou antes do prazo. recomendo.",
         "muito bom mesmo, vale cada centavo."]
    )
    negativos = result.pipeline.predict(
        ["produto pessimo, parou de funcionar. quero meu dinheiro de volta.",
         "chegou quebrado e o suporte nunca respondeu."]
    )
    assert list(positivos) == ["positivo", "positivo"]
    assert list(negativos) == ["negativo", "negativo"]


def test_validacao_cruzada_reporta_todos_os_folds(frame: pd.DataFrame) -> None:
    metrics = evaluate(frame, folds=3)
    assert len(metrics["f1_macro_por_fold"]) == 3
    assert metrics["f1_macro_medio"] > 0.85


def test_salvar_e_carregar_preserva_predicoes(frame: pd.DataFrame, tmp_path: Path) -> None:
    result = train(frame, random_state=0)
    path = save_model(result.pipeline, tmp_path / "modelo.joblib")
    recarregado = load_model(path)
    textos = frame["text"].head(20).tolist()
    assert list(recarregado.predict(textos)) == list(result.pipeline.predict(textos))


def test_top_features_retorna_termos_por_classe(frame: pd.DataFrame) -> None:
    result = train(frame, random_state=0)
    features = top_features(result.pipeline, k=5)
    assert set(features) == {"positivo", "negativo"}
    assert all(len(terms) == 5 for terms in features.values())


def test_pipeline_calibrado_expoe_probabilidades(frame: pd.DataFrame) -> None:
    pipeline = build_pipeline(calibrated=True)
    pipeline.fit(frame["text"].tolist(), frame["label"].tolist())
    probabilities = pipeline.predict_proba(["produto excelente, recomendo"])
    assert probabilities.shape == (1, 2)
    assert abs(float(probabilities.sum()) - 1.0) < 1e-6
