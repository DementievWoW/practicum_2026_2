# 0026. Эксперимент ml_scraber

Дата — 2026-12-16. Статус — эксперимент, не замена рабочего пайплайна. Workspace — `ml_scraber.code-workspace`; физический каталог проекта не перемещался.

## Протокол

Используются сырые кандидаты и варианты границ со сдвигами ±2. В обучении учтены 1186 естественных интервалов и 446 добавленных только при fit; добавленные интервалы не означают достижимости кандидатов на оценке. Пороги выбраны раздельно на dev: verify 0,8, retype 0,01, boundary 0,8 и both 0,8.

## Результаты

`Q` — `q_supported`, не официальный итоговый Score; exact macro — поклассовый exact-span F1. FP — число пустых документов с предсказанием; знаменатель dev 16, blind 80. CPU — прогретая медианная задержка одного документа, мс; dev 1272 и blind 1200 измерений. Значения округлены.

| Вариант | Dev Q / exact macro | Dev CPU мс / FP | Blind Q / exact macro | Blind CPU мс / FP |
|---|---:|---:|---:|---:|
| raw | 0,514 / 0,505 | 0,377 / 4 | 0,377 / 0,350 | 0,350 / 0 |
| verify | 0,745 / 0,745 | 9,686 / 0 | 0,081 / 0,077 | 7,841 / 0 |
| retype | 0,778 / 0,771 | 9,875 / 4 | 0,416 / 0,410 | 8,151 / 2 |
| boundary | 0,745 / 0,745 | 9,683 / 0 | 0,081 / 0,077 | 7,904 / 0 |
| both | 0,778 / 0,778 | 10,097 / 0 | 0,081 / 0,077 | 7,957 / 0 |

На blind verify, boundary и both резко теряют качество относительно dev; retype выше raw по Q, но имеет FP на пустых и существенно большую задержку. Перенос на независимые реальные документы и сквозное качество не доказаны; нужны дальнейшая проверка и контроль FP и CPU.

## Воспроизведение

Команды записывают артефакты; сохранить существующие результаты перед повтором. Генераторы: `scripts/ner/scraber_data.py` и `scripts/ner/scraber_blind.py`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tmp/kilo/cycle-crf-deps:scripts/ner python3 -Bu scripts/ner/scraber.py --crf experiments/ner/cycle/crf
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tmp/kilo/cycle-crf-deps:scripts/ner python3 -Bu scripts/ner/scraber.py --final
```

Источники: [dev-report](../../../experiments/ner/ml_scraber/dev-report.json), [final-report](../../../experiments/ner/ml_scraber/final-report.json).
