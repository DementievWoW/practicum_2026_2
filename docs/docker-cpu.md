# Запуск в Docker на CPU

Из корня проекта соберите образ. При сборке Docker скачает базовый образ
Python 3.11, системные и Python-пакеты. Веса берутся из проекта и должны быть
доступны в следующих путях при сборке.

- `experiments/ner/lex-pilot/E8.pt`
- `experiments/ner/ml_scraber/c200/sparse.pt`
- `experiments/ner/ml_scraber/c200/verifier.joblib`

```bash
docker build -t practicum-cpu:local .
```

При сборке Docker проверяет SHA-256 всех трёх файлов весов.

Запуск использует Tesseract с языками `rus+eng` и Poppler для PDF.
Подготовьте входной каталог с `text_input.jsonl` и подкаталогом `images/`,
а также пустой выходной каталог. Выполните команду с абсолютными путями.

```bash
docker run --rm --network none \
  --mount type=bind,source=/absolute/input,target=/data/input,readonly \
  --mount type=bind,source=/absolute/output,target=/data/output \
  practicum-cpu:local \
  python predict.py --input /data/input --output /data/output
```

В выходном каталоге появятся `text_pred.jsonl` и `img_pred.jsonl`.
Параметр `--gpus` для этого запуска не нужен.

Если Docker Desktop выключен, а системный Docker работает, используйте
`docker --context default` в обеих командах.
