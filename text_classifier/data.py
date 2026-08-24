"""Carregamento e validacao do dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("text", "label")


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Le um CSV com as colunas `text` e `label`.

    Levanta `FileNotFoundError` se o arquivo nao existir e `ValueError` se as
    colunas obrigatorias estiverem ausentes ou se o dataset ficar vazio depois
    da limpeza.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset nao encontrado em {path}. "
            "Rode `python scripts/make_sample_data.py` para gerar o exemplo."
        )

    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Colunas obrigatorias ausentes em {path}: {', '.join(missing)}. "
            f"Esperado: {', '.join(REQUIRED_COLUMNS)}."
        )

    frame = frame.loc[:, list(REQUIRED_COLUMNS)].copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip()
    frame = frame[(frame["text"] != "") & (frame["label"] != "")]
    frame = frame.drop_duplicates(subset=["text"]).reset_index(drop=True)

    if frame.empty:
        raise ValueError(f"Nenhuma linha valida em {path} depois da limpeza.")

    if frame["label"].nunique() < 2:
        raise ValueError(
            "O dataset precisa de pelo menos duas classes distintas para treinar."
        )

    return frame


def class_distribution(frame: pd.DataFrame) -> dict[str, int]:
    """Retorna a contagem de exemplos por classe."""
    counts = frame["label"].value_counts()
    return {str(label): int(count) for label, count in counts.items()}
