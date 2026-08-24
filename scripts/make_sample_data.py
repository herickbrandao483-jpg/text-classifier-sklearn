"""Gera o dataset de exemplo (`data/reviews.csv`).

O dataset e sintetico e montado a partir de combinacoes de fragmentos reais de
linguagem usada em avaliacoes de produto em portugues. Ele existe para que o
repositorio funcione sem depender de download externo. Para um caso real,
substitua `data/reviews.csv` por dados proprios com as mesmas colunas
(`text`, `label`).

Uso:
    python scripts/make_sample_data.py --output data/reviews.csv --seed 42
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random
from pathlib import Path

POSITIVE_OPENINGS = [
    "produto excelente",
    "chegou antes do prazo",
    "superou minhas expectativas",
    "muito bom mesmo",
    "recomendo demais",
    "custo beneficio otimo",
    "qualidade impressionante",
    "estou muito satisfeito",
]

POSITIVE_BODIES = [
    "a embalagem veio bem protegida",
    "o acabamento e caprichado",
    "funciona exatamente como descrito",
    "o material parece duravel",
    "o atendimento do vendedor foi atencioso",
    "vale cada centavo que paguei",
    "ja e a segunda vez que compro",
    "usei por semanas e continua perfeito",
]

POSITIVE_CLOSINGS = [
    "compraria de novo sem pensar",
    "nota dez",
    "recomendo para qualquer pessoa",
    "estou usando todos os dias",
    "melhor compra do ano",
    "servico impecavel",
]

NEGATIVE_OPENINGS = [
    "produto pessimo",
    "chegou quebrado",
    "nao recomendo",
    "muito decepcionado",
    "propaganda enganosa",
    "qualidade sofrivel",
    "dinheiro jogado fora",
    "experiencia horrivel",
]

NEGATIVE_BODIES = [
    "a embalagem veio amassada e rasgada",
    "parou de funcionar na primeira semana",
    "o material e fraco e frageis demais",
    "nao corresponde a descricao do anuncio",
    "o suporte nunca respondeu meu chamado",
    "veio faltando peca dentro da caixa",
    "o acabamento e grosseiro",
    "atrasou mais de vinte dias para chegar",
]

NEGATIVE_CLOSINGS = [
    "quero meu dinheiro de volta",
    "nunca mais compro nessa loja",
    "vou abrir reclamacao no procon",
    "perda total de tempo",
    "arrependido da compra",
    "nao vale o preco cobrado",
]


def _build(openings, bodies, closings, label, rng, limit):
    combos = list(itertools.product(openings, bodies, closings))
    rng.shuffle(combos)
    rows = []
    for opening, body, closing in combos[:limit]:
        rows.append({"text": f"{opening}, {body}. {closing}.", "label": label})
    return rows


def build_dataset(per_class: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows = _build(
        POSITIVE_OPENINGS, POSITIVE_BODIES, POSITIVE_CLOSINGS, "positivo", rng, per_class
    )
    rows += _build(
        NEGATIVE_OPENINGS, NEGATIVE_BODIES, NEGATIVE_CLOSINGS, "negativo", rng, per_class
    )
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/reviews.csv", type=Path)
    parser.add_argument("--per-class", default=200, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    rows = build_dataset(args.per_class, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)} exemplos escritos em {args.output}")


if __name__ == "__main__":
    main()
