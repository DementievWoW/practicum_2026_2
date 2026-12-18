# 0037. Арбитраж objections trial-v2

Дата — 2026-12-17. Статус — исследовательский эксперимент, production не меняется.

## Протокол

Challenge final содержит 448 документов, из них 384 направлены на арбитраж. Генератор узкоспециализирован; PERSON и место рождения исключены, чтобы избежать невалидной или фоновой таксономии. Пул кандидатов одинаков для всех вариантов арбитра, но не для baseline V6.

`Q_active` — macro Q по классам, имеющим gold или предсказания на challenge; его нельзя сравнивать с полным Q по 51 классу. Сравниваются logit без BERT и BERT для local, wide и object. Object меняет не только представление объекта, но и окно evidence и порог; scores не калиброваны, поэтому эффект объекта отдельно не выделен.

## Challenge final

| Маршрут | Q_active | TP | FP | p95, мс |
|---|---:|---:|---:|---:|
| V6 baseline | 0,2222 | 64 | 64 | 4,73 |
| logit-local | 0,5604 | 192 | 184 | 5,87 |
| logit-wide | 0,6825 | 208 | 168 | 6,52 |
| logit-object | 0,6737 | 208 | 176 | 6,17 |
| bert-local | 0,5556 | 192 | 192 | 16,76 |
| bert-wide | 0,6085 | 160 | 78 | 21,97 |
| bert-object | 0,6095 | 160 | 75 | 24,10 |

p95 измерен в одном потоке с отдельным вызовом encoder на каждую гипотезу, без общего shared encoder. На этом challenge BERT не улучшил Q_active относительно соответствующих logit-вариантов и увеличил задержку; общий пул арбитров не превращает сравнение с V6 в изолированную абляцию арбитра.

## Перенос и решение

На старом C200 (406 документов) полный Q baseline 0,7985; проверенные варианты переноса ниже: logit-wide 0,7463, bert-wide 0,6700, bert-object 0,6665. Это не подтверждает обобщение на более широкий набор. Production не менять.

Источники агрегатов: [results.json](../../../experiments/ner/ml_scraber/objections/trial-v2/results.json), [transfer.json](../../../experiments/ner/ml_scraber/objections/trial-v2/transfer.json), [frozen.json](../../../experiments/ner/ml_scraber/objections/trial-v2/frozen.json).
