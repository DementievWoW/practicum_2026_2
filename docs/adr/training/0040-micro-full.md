# 0040. Полное обучение micro μP

Дата — 2026-12-17. Статус — исследовательский эксперимент, без внедрения.

## Протокол

Две модели μP шириной 128 и 256 обучены с нуля на полном train C200: 210 200 документов, 5 078 563 токена и 69 166 слабых указателей. Seed 42, четыре эпохи и 13 140 шагов на модель. Передача в Colab T4 не завершена, освобождение подтверждено; обучение проведено локально на NVIDIA GeForce RTX 2060 with Max-Q Design. Время обучения — 405,268 и 806,654 с соответственно.

## Результаты

На C200 Q полного обучения для ширин 128 / 256 — 0,6340 / 0,6811 против 0,5743 / 0,5601 в пилоте; exact F1 — 0,6028 / 0,6031 против 0,5257 / 0,5498. Это наблюдаемое сравнение, а не доказательство причинного влияния слабого указателя. C200 и Roadmap уже использовались ранее и не являются независимым blind; Q не является полным официальным Score.

Отключение канала правил V3 снижает Q на C200 до 0,3507 / 0,3861. При INT8 Linear без MuReadout Q — 0,6389 / 0,6810; p95 CPU FP32 — 5,408 / 10,060 мс, INT8 — 6,340 / 9,237 мс: ускорение не гарантировано.

Калибровка прибавок к V6 с бюджетом +10 FP выбрала порог 1,0 для обеих моделей. На C200 V6 и оба объединения дают Q 0,7985 и TP/FP/FN 227/15/79, при p95 4,811 мс для V6 и 10,322 / 15,814 мс для объединений. На Roadmap Q V6 и объединений одинаков — 0,1661. Оснований для внедрения нет.

## Команды

В окружении `gpu_env` подготовка, затем локальное обучение и оценка с указанными переменными окружения и `mup==1.0.0`:

```bash
python -B scripts/ner/micro_full.py
PYTHONPATH=/tmp/kilo/sfe-deps:scripts/ner OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/ner/micro_full.py --local
PYTHONPATH=/tmp/kilo/sfe-deps:scripts/ner OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/ner/micro_full_eval.py
```

Источники агрегатов: [results.json](../../../experiments/ner/ml_scraber/micro-full/results.json), [frozen.json](../../../experiments/ner/ml_scraber/micro-full/frozen.json), [manifest.json](../../../experiments/ner/ml_scraber/micro-full/manifest.json).
