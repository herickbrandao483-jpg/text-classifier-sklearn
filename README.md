# text-classifier-sklearn

Classificador de texto em português com **TF-IDF + LinearSVC** (scikit-learn), com CLI para treinar, avaliar por validação cruzada e classificar textos novos.

O objetivo é ser um esqueleto honesto de classificação de texto: pipeline versionável, split estratificado, métricas por classe, serialização do modelo e testes automatizados — tudo rodando sem depender de GPU, API paga ou download externo.

## O que tem aqui

| Arquivo | Papel |
| --- | --- |
| `text_classifier/data.py` | Leitura e validação do CSV (`text`, `label`), deduplicação e checagens de sanidade |
| `text_classifier/pipeline.py` | Pipeline TF-IDF → LinearSVC, treino, validação cruzada, persistência e inspeção de termos |
| `text_classifier/cli.py` | CLI com os subcomandos `train`, `evaluate` e `predict` |
| `scripts/make_sample_data.py` | Gera o dataset de exemplo em `data/reviews.csv` |
| `tests/test_pipeline.py` | 9 testes cobrindo dados, treino, persistência e calibração |

## Instalação

```bash
git clone https://github.com/herickbrandao483-jpg/text-classifier-sklearn.git
cd text-classifier-sklearn

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python scripts/make_sample_data.py   # gera data/reviews.csv
```

Requer Python 3.9+.

## Exemplo de uso

**Treinar e salvar o modelo:**

```bash
python -m text_classifier.cli train --show-features 6
```

```
dataset: 400 exemplos, distribuicao {'positivo': 200, 'negativo': 200}
treino=320 teste=80 acuracia=1.0000 f1_macro=1.0000
              precision    recall  f1-score   support

    negativo       1.00      1.00      1.00        40
    positivo       1.00      1.00      1.00        40

    accuracy                           1.00        80
modelo salvo em models/classifier.joblib
termos mais indicativos de 'negativo': nao, da, acabamento grosseiro, grosseiro, da compra, arrependido
termos mais indicativos de 'positivo': acabamento caprichado, caprichado, dez, nota dez, nota, servico impecavel
```

**Validação cruzada:**

```bash
python -m text_classifier.cli evaluate --folds 5
```

```json
{
  "folds": 5,
  "f1_macro_por_fold": [1.0, 1.0, 1.0, 1.0, 1.0],
  "f1_macro_medio": 1.0,
  "desvio_padrao": 0.0
}
```

**Classificar textos novos:**

```bash
python -m text_classifier.cli predict "produto excelente, chegou antes do prazo" \
                                      "veio quebrado e o suporte nunca respondeu"
```

```
positivo	(margem +0.686)	produto excelente, chegou antes do prazo
negativo	(margem -0.449)	veio quebrado e o suporte nunca respondeu
```

Também dá para passar textos por stdin:

```bash
cat frases.txt | python -m text_classifier.cli predict
```

**Como biblioteca:**

```python
from text_classifier import load_dataset, train, save_model

frame = load_dataset("data/reviews.csv")
result = train(frame, ngram_max=2, C=1.0)
print(result.summary())
save_model(result.pipeline, "models/classifier.joblib")
```

## Sobre a acurácia de 100%

O dataset de exemplo é **sintético**: `scripts/make_sample_data.py` combina fragmentos de abertura, corpo e fecho típicos de avaliações positivas e negativas. As classes ficam linearmente separáveis, então o modelo acerta tudo. Isso valida o encanamento, **não** a dificuldade da tarefa.

Para medir desempenho de verdade, troque `data/reviews.csv` por dados reais com as mesmas colunas:

```csv
text,label
"o produto chegou no prazo mas a caixa estava amassada",neutro
...
```

O pipeline aceita qualquer número de classes — o `classification_report` e o `f1_macro` se ajustam sozinhos.

## Ajustes disponíveis

```bash
python -m text_classifier.cli train --ngram-max 3 --C 0.5 --test-size 0.3 --seed 7
python -m text_classifier.cli evaluate --data meus_dados.csv --folds 10
```

Para obter probabilidades em vez de margens, use `build_pipeline(calibrated=True)` — isso envolve o `LinearSVC` num `CalibratedClassifierCV` e habilita `predict_proba`.

## Testes

```bash
python -m pytest tests/ -q
```

```
.........                                                                [100%]
9 passed in 1.86s
```

## Licença

[MIT](LICENSE)
