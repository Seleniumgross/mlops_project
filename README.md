# Прогноз цены аренды в Лондоне

Модель оценивает цену аренды по району, типу жилья и характеристикам квартиры. Обучение читает объявления из S3 и сохраняет модель в `model.pkl`. API загружает этот файл и возвращает цену для одного объявления

## Что открыть

| Папка | Что в ней лежит |
| --- | --- |
| [training/](training/) | Весь процесс обучения в [training/train.py](training/train.py). Чтение и очистка данных в [training/data.py](training/data.py), сборка и сохранение пайплайна в [training/model.py](training/model.py) |
| [api/](api/) | Обработчик запроса в [api/api.py](api/api.py) и пример объявления в [api/example.json](api/example.json) |
| [docker/](docker/) | [docker/Dockerfile.train](docker/Dockerfile.train) для обучения и [docker/Dockerfile.api](docker/Dockerfile.api) для API. Оба сервиса запускает [compose.yaml](compose.yaml) из корня проекта |
| [notebooks/](notebooks/) | Три тетрадки с расчётами и выводами. Порядок запуска указан ниже |
| [streamlit/](streamlit/) | Интерфейс [streamlit/app.py](streamlit/app.py) и два CSV с прогнозами за март и сентябрь |
| [tests/](tests/) | Проверки данных в [tests/test_data.py](tests/test_data.py), пайплайна и API в [tests/test_pipeline.py](tests/test_pipeline.py) |
| [.github/workflows/](.github/workflows/) | [.github/workflows/tests.yml](.github/workflows/tests.yml) запускает тесты при каждом push и pull request |
| [requirements/](requirements/) | Все библиотеки и их версии в [requirements/all.txt](requirements/all.txt). Комментарии поясняют, где используется каждая группа |

## С чего начать

Нажмите **Code -> Download ZIP**, распакуйте архив и откройте терминал в папке с `compose.yaml`. Выполняйте все команды из этой папки

Для локального запуска один раз установите все библиотеки в окружении Python 3.12

```bash
python -m pip install -r requirements/all.txt
```

В Docker библиотеки устанавливаются автоматически при сборке образов

## Как получить прогноз

### 1. Подключите S3

1. Скопируйте [.env.example](.env.example) в той же папке под именем `.env`
2. В `.env` укажите два значения из чата курса. В `AWS_ACCESS_KEY_ID` впишите значение `KEY_ID`, в `AWS_SECRET_ACCESS_KEY` - значение `ACCESS_KEY`

Остальные настройки оставьте как есть. Файл `s3://mlops26-course-bucket/prepared/listings.csv` загрузится автоматически

### 2. Запустите обучение и API

Выберите один вариант

**Через Docker** запустите Docker Desktop и выполните

```bash
docker compose up --build
```

Дождитесь, пока `train` сохранит `/models/model.pkl` в общий том и завершится с кодом 0. Затем автоматически запустится `api`

**Без Docker** выполните команды по очереди

```bash
python -m training.train
python -m uvicorn api.api:app --port 8000
```

При таком запуске модель сохраняется в `artifacts/model.pkl`

### 3. Отправьте объявление в API

Откройте второй терминал в корневой папке скачанного репозитория, где лежит `compose.yaml`

В Windows PowerShell замените `curl` на `curl.exe`

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@api/example.json"
```

Для [api/example.json](api/example.json) на учебных данных вернётся `{"predicted_price": 171.5}`. Для остановки нажмите `Ctrl+C` в первом терминале. Если запускали через Docker, выполните `docker compose down`

## Как запустить тетрадки

Подключите S3 по инструкции из шага 1 и запустите JupyterLab

```bash
python -m jupyterlab
```

В JupyterLab откройте тетрадку и выберите **Run -> Run All Cells**. Каждая тетрадка запускается отдельно

1. [notebooks/01_training.ipynb](notebooks/01_training.ipynb) - сравните ошибки дерева и прогноза по медиане
2. [notebooks/02_pipeline.ipynb](notebooks/02_pipeline.ipynb) - проверьте, что прогнозы совпадают до и после загрузки `artifacts/model.pkl`
3. [notebooks/03_mlflow.ipynb](notebooks/03_mlflow.ipynb) - сравните два запуска MLflow в последней ячейке. Параметры, метрики и модели сохраняются в `artifacts/mlruns`

## Как сравнить прогнозы в Streamlit

Streamlit и тесты работают без ключей S3 и Docker

```bash
streamlit run streamlit/app.py
```

Откройте [localhost:8501](http://localhost:8501). На экране уже есть сравнение за март и сентябрь. Чтобы сравнить свои выборки, загрузите слева два CSV со столбцом `predicted_price`

## Как запустить тесты

```bash
pytest
```

Ожидаемый результат - `6 passed`
