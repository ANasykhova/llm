# Как повторить эксперименты

[Результаты по вертикалям](../results/README.md) · [Инструкция для V6](../final/README.md)

Все команды я привела для запуска **из корня репозитория** в активированном окружении Python 3.12. Исходные `train.csv`, `val.csv` и `test.csv` должны лежать в `data/`. Для другой папки укажите её путь в `--data`. Модули запускаются через `python -m`, чтобы использовать общие функции из `final/`.

## Основные версии

```bash
python -m pip install -r requirements.txt
python -m experiments.explore --data data --adversarial
python -m experiments.baselines --data data
python -m experiments.versions --data data --validate
python -m experiments.versions --data data --holdout
python -m experiments.versions --data data --cv
python -m experiments.versions --data data --output-dir artifacts
```

* [explore.py](explore.py) показывает состав выборок до очистки, долю целевых цен и статистики длины диалогов. С ключом `--adversarial` дополнительно проверяет, как хорошо по сообщениям покупателя можно отличить `val` от `test`. Вывод содержит только агрегаты.
* [baselines.py](baselines.py) сравнивает ранние модели из [early/](early/) с обновлёнными признаками, проверяет глубину CatBoost и несколько ансамблей. Метрику считает на `val`. В первых экспериментах признаки для `val` и `test` считались одним пакетом. При обучении используется только `train`.
* [versions.py](versions.py) обучает общий ансамбль один раз на каждое разбиение и воспроизводит шесть версий на одних и тех же данных. Выбор `--validate`, `--holdout` или `--cv` определяет проверку. Без флагов используется `--validate`. С `--output-dir` программа обучает модели на `train + val` и записывает `v1.csv`, `v2.csv`, `v3.csv`, `v4.csv`, `v5.csv` и `v6.csv` в указанную папку.

| Версия | Как получаю прогноз |
|---|---|
| Базовая | Выбираю кандидата по оценке ансамбля и порогу вертикали в [solve.py](../final/solve.py). |
| V1 | Применяю [decision.py](../final/decision.py) и повторяю выбор. |
| V2 | Передаю результат V1 в [refine.py](../final/refine.py). |
| V3 | Проверяю контекст V2 в [dialogue.py](../final/dialogue.py). |
| V4 | Обрабатываю V3 в [negotiation.py](../final/negotiation.py) и [wording.py](../final/wording.py). |
| V5 | В [service_terms.py](service_terms.py) проверяю условия сделки в Services по ответам V2, V4 и оценкам моделей. |
| **V6** | К ответам V4 добавляю проверку наличия предложения и точного текста суммы из [gate.py](../final/gate.py) и [review.py](../final/review.py). Правила V5 в V6 не входят. |

Для получения файла лучшей версии достаточно `python final/solve.py --data data --output answer.csv`. Чтобы сравнить его с общим скриптом, я использовала `cmp answer.csv artifacts/v6.csv`.

## Пять изменений к V3 и голосование в Services

```bash
python -m experiments.compare4 --data data --gates
python -m experiments.compare4 --data data --cv --gates
python -m unittest experiments.test_services -v
```

В [compare4.py](compare4.py) я сравнила варианты на одинаковых разбиениях. `wording` и `roles` — два изменения в правилах по отдельности. `v4` объединяет их. [alternatives.py](alternatives.py) содержит поиск похожих примеров, снижение веса спорных меток и попарное ранжирование. С ключом `--gates` дополнительно запускается [votes.py](votes.py). В нём я проверяла число голосов, запрет менять `NONE` и пороги отказа. Пять синтетических тестов для правил V5 вынесла в [test_services.py](test_services.py).

## Опыты с RuBERT-tiny2

Для этого блока нужны PyTorch и Transformers. Ниже я привела команды с CPU-сборкой PyTorch для Linux. При первом запуске Transformers загружает [cointegrated/rubert-tiny2](https://huggingface.co/cointegrated/rubert-tiny2). Если веса уже скачаны, добавьте к команде параметр `--model /путь/к/модели`. Обработка сообщений выполняется локально.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/requirements.txt
python -m experiments.baselines --data data --early-bert
python -m experiments.compare --data data
python -m experiments.compare --data data --cv
python -m experiments.compare5 --data data
```

1. В [early/context_model.py](early/context_model.py) обучила первый классификатор с маркером суммы. Сравнила три эпохи и среднее с ранним CatBoost.
2. В [compare.py](compare.py) объединила фиксированные представления контекста из [embed.py](embed.py) и числовые признаки. В [ranker.py](ranker.py) сравнила все суммы чата с учётом варианта `NONE`. В [services.py](services.py) обучила отдельную модель Services. Проверила доли моделей, пороги и правила V2 и V3. Ключ `--cv` запускает более длительное обучение на четырёх разбиениях.
3. В [compare5.py](compare5.py) проверила дообучение из [finetune.py](finetune.py) и смешивание с основным ансамблем до правил V4. Для экономии вычислений в этом опыте обучала RuBERT на трёх из четырёх частей `train` и оценивала на первой части и `val`.

Веса и оценки отдельных кандидатов не сохраняю. Запуски с нейросетями могут немного различаться из-за численной точности и порядка обработки батчей. Воспроизведение версий V1–V6 от этих экспериментов не зависит.

## Проверка готовых файлов

После запуска с `--output-dir artifacts` можно сверить версии и оценить максимальный возможный эффект от исправлений при известных округлённых F1 предыдущей отправки. Порядок оценок для `--scores` — Goods, Realty, Services, Transport.

```bash
python final/audit.py --data data --current artifacts/v6.csv --previous artifacts/v4.csv
python final/audit.py --data data --current artifacts/v4.csv --previous artifacts/v2.csv --scores 0.945 0.944 0.855 0.942
python -m experiments.services_bound
```

В [services_bound.py](services_bound.py) использовала агрегированные числа для Services из отправок V2 и V4 и количество прогнозов с ценой в V5. Скрипт показывает возможные сценарии изменения числа совпадений. Результаты реальных отправок привела в [общей таблице](../README.md).
