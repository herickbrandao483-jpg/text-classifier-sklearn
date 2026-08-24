"""Interface de linha de comando.

Exemplos:
    python -m text_classifier.cli train --data data/reviews.csv
    python -m text_classifier.cli evaluate --data data/reviews.csv --folds 5
    python -m text_classifier.cli predict "produto excelente, chegou rapido"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import class_distribution, load_dataset
from .pipeline import evaluate, load_model, save_model, top_features, train

DEFAULT_DATA = Path("data/reviews.csv")
DEFAULT_MODEL = Path("models/classifier.joblib")


def _cmd_train(args: argparse.Namespace) -> int:
    frame = load_dataset(args.data)
    print(f"dataset: {len(frame)} exemplos, distribuicao {class_distribution(frame)}")

    result = train(
        frame,
        test_size=args.test_size,
        random_state=args.seed,
        ngram_max=args.ngram_max,
        C=args.C,
    )
    print(result.summary())
    print(result.report)

    path = save_model(result.pipeline, args.model)
    print(f"modelo salvo em {path}")

    if args.show_features:
        for label, terms in top_features(result.pipeline, k=args.show_features).items():
            print(f"termos mais indicativos de '{label}': {', '.join(terms)}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    frame = load_dataset(args.data)
    metrics = evaluate(frame, folds=args.folds, ngram_max=args.ngram_max, C=args.C)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    pipeline = load_model(args.model)
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        print("nenhum texto informado (passe como argumento ou via stdin)", file=sys.stderr)
        return 2

    predictions = pipeline.predict(texts)
    scores = None
    if hasattr(pipeline.named_steps["clf"], "decision_function"):
        scores = pipeline.decision_function(texts)

    for index, (text, label) in enumerate(zip(texts, predictions)):
        line = f"{label}\t{text}"
        if scores is not None and scores.ndim == 1:
            line = f"{label}\t(margem {scores[index]:+.3f})\t{text}"
        print(line)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="text-classifier",
        description="Classificador de texto em portugues com TF-IDF + LinearSVC.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=DEFAULT_DATA, help="CSV com colunas text,label")
    common.add_argument("--ngram-max", type=int, default=2, help="maior n de n-gramas (default: 2)")
    common.add_argument("--C", type=float, default=1.0, help="regularizacao do LinearSVC")

    train_parser = subparsers.add_parser("train", parents=[common], help="treina e salva o modelo")
    train_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--show-features", type=int, default=0, metavar="K", help="mostra os K termos por classe"
    )
    train_parser.set_defaults(func=_cmd_train)

    eval_parser = subparsers.add_parser(
        "evaluate", parents=[common], help="validacao cruzada estratificada"
    )
    eval_parser.add_argument("--folds", type=int, default=5)
    eval_parser.set_defaults(func=_cmd_evaluate)

    predict_parser = subparsers.add_parser("predict", help="classifica textos novos")
    predict_parser.add_argument("text", nargs="*", help="textos a classificar (ou use stdin)")
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    predict_parser.set_defaults(func=_cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as error:
        print(f"erro: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
