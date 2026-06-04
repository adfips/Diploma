# Bandit Rollout API

REST API-сервис для адаптивной выкатки фичей на основе алгоритмов многорукого бандита.

Сервис умеет:

- создавать эксперименты с несколькими вариантами фичи;
- назначать пользователю вариант через `POST /assign`;
- принимать бинарный `reward` через `POST /reward`;
- обновлять статистику и состояние политики выбора;
- отдавать текущую статистику и историю эксперимента;
- сравнивать `fixed_ab`, `ucb` и `linucb` в симуляторе.

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API будет доступен по адресу:

```text
http://127.0.0.1:8000
```

Документация FastAPI:

```text
http://127.0.0.1:8000/docs
```

## Основные эндпоинты

- `POST /experiments` - создать эксперимент;
- `POST /assign` - получить вариант фичи для пользователя;
- `POST /reward` - отправить результат показа;
- `GET /experiments/{experiment_id}/stats` - получить текущую статистику;
- `GET /experiments/{experiment_id}/history` - получить историю событий;
- `POST /experiments/{experiment_id}/stop` - остановить эксперимент.

## Политики

- `fixed_ab` - равномерное распределение трафика;
- `ucb` - адаптивный выбор по Upper Confidence Bound;
- `linucb` - контекстный выбор с учетом признаков пользователя.

## Симуляция

```bash
python -m simulator.run_simulation --policy ucb --environment simple_good --steps 1000 --seed 42
python -m simulator.run_simulation --policy ucb --environment simple_bad --steps 1000 --seed 42
python -m simulator.run_simulation --policy linucb --environment contextual --steps 1000 --seed 42
```

## Тесты

```bash
pytest -q
```

## Структура

```text
app/        FastAPI-сервис, схемы, хранилище и политики
simulator/  симуляционная среда и построение графиков
tests/      автоматические тесты
```
