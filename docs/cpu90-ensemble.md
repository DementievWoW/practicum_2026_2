# Проверка собственных текстовых моделей CPU90

В экспериментальной сборке один процесс загружает детектор 11b и выбранные модели Micro перед созданием рабочих процессов. Обработка выполняется на CPU без сети. Сборка по умолчанию работает как 11b. Дополнительные режимы позволяют воспроизвести сравнение. Объединение снизило качество на проверенных наборах.

| Режим | Что добавляем к 11b | Перефразированные 440 пар | Сложные 240 пар Reviewed |
|---|---|---:|---:|
| `release` | Сохраняем 11b без добавлений | **74,43%** | **69,67%** |
| `add128` | Micro-128 | 67,95% | 39,07% |
| `add256` | Micro-256 | 67,27% | 38,11% |
| `micro_union` | Достаточно голоса одной из двух Micro | 63,85% | 32,18% |
| `micro_agree` | Обе Micro совпали по типу и границам | 73,31% | 62,44% |

Здесь и далее сумма равна 0,7 × Q текста + 0,3 × Q страниц. Один документ даёт одну пару. В рабочей копии числа доступны в `experiments/ner/ml_scraber/cpu90-22/results.json` и `components.json`. Значения для одиночных Micro без 11b приведены отдельно в `docs/adr/training/0047-cpu90-fusion.md`.

## Запуск в Docker

Для Linux x86-64 с Docker нужны базовый образ CPU90-11b и ZIP дополнения. Из корня рабочей копии выполните команды ниже. Если базовый образ уже загружен, пропустите `docker load`. При использовании отдельно скачанных файлов подставьте их пути. Папка с распакованным дополнением служит контекстом сборки.

```bash
docker load -i release/cpu90-11b/practicum-cpu.tar.gz
test "$(docker image inspect -f '{{.Id}}' practicum-cpu:cpu90-11b)" = \
  sha256:6a55ddbf408dfe314e5b0b7a9fa215aad77b4ceff399058bac767fbdbffd5922
lab=$(mktemp -d)
unzip -q release/cpu90-micro22/micro-addon.zip -d "$lab"
docker build --network none -t practicum-cpu:lab-micro22 "$lab"
```

В каталоге `input` разместите UTF-8 файл `text_input.jsonl` с полями `id` и `text`. Необязательный каталог `input/images` может содержать PNG, JPEG и PDF. Для каждого запуска используйте пустой каталог вывода.

```bash
mkdir -p out-agree
docker run --rm --network none \
  -v "$PWD/input:/data/input:ro" -v "$PWD/out-agree:/data/output" \
  practicum-cpu:lab-micro22 python scripts/ner/cpu90_ensemble_cli.py \
  --mode micro_agree --input /data/input --output /data/output
```

Для режима `release` можно закончить команду на имени образа. Число процессов выбирается по доступным CPU и квоте контейнера, его можно указать через `--workers`. В `text_pred.jsonl` сохраняются полуоткрытые интервалы символов. В `img_pred.jsonl` записываются рамки по страницам с нуля. Для изображений используется штатное чтение текста, а для проекции интервалов на страницу сохраняется исходная система координат 11b.

## Локальный запуск из рабочей копии

Понадобятся окружение 11b и пакет `mup==1.0.0`. ZIP уже содержит шесть нужных модулей этого пакета и лицензию MIT. Повторно собрать дополнение можно командой `python scripts/ner/cpu90_ensemble_package.py /tmp/new-micro-addon.zip` с новым именем файла.

```bash
python scripts/ner/cpu90_ensemble_cli.py --input input --output out-11b
python scripts/ner/cpu90_ensemble_cli.py --input input --output out-128 --mode add128 --workers 2
```

При наличии `scripts/ner` в `PYTHONPATH` можно переиспользовать загруженный детектор.

```python
from cpu90_ensemble_cli import Detector

detector = Detector("add128")
print(detector.text({"id": "demo", "text": "Email demo@example.org"}))
```

Режим `release` использует три штатных файла 11b. Для Micro нужны `experiments/ner/ml_scraber/micro-full/manifest.json`, выбранные веса `w128.pt` и/или `w256.pt` и соответствующие файлы `.sha256`. Загрузчик сверяет контрольные суммы до чтения весов. Для обеих Micro признаки строятся один раз на текст.

Все интервалы и уровни уверенности 11b сохраняются. Из свободных интервалов выбирается непересекающийся набор с максимальной суммой голосов. Для добавлений задан условный уровень `confidence=0.80`. Если токенов нет или их больше 512, возвращается результат 11b для всего текста или страницы без обрезки.

## Проверка

```bash
PYTHONPATH=scripts/ner python -m pytest -q scripts/ner/test_cpu90_ensemble_cli.py
```

Для проверки с весами задайте `CPU90_REPLAY` равным пути к каталогу эксперимента с файлами `paired.jsonl` и `predictions.jsonl`. Тесты сверяют первые восемь пар с сохранённым OCR и проекцией рамок. Для `add128` и `add256` эталон собирается из сохранённых интервалов 11b и выбранной Micro. Отдельно проверяется текстовый запуск CLI с двумя процессами.
