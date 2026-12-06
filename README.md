# Прогноз цены аренды в Лондоне

Учебный проект по MLOps. По району, типу жилья и характеристикам объявления модель оценивает цену `price`. Одно наблюдение - объявление в дату выгрузки

Данные лежат в Yandex Object Storage в `s3://mlops26-course-bucket/prepared/listings.csv`. Для доступа скопируйте `.env.example` в `.env`. В `AWS_ACCESS_KEY_ID` запишите учебный `KEY_ID`, в `AWS_SECRET_ACCESS_KEY` - `ACCESS_KEY`. Адрес хранилища, регион, бакет и путь уже заполнены

## Обучение в ноутбуке

Понадобится Python 3.12. Из корня проекта выполните команды ниже

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

В Windows PowerShell для активации окружения используйте `.\.venv\Scripts\Activate.ps1`. В Jupyter откройте `01_training.ipynb` и выполните ячейки сверху вниз. Ноутбук сам прочитает CSV из бакета

`02_pipeline.ipynb` можно запустить в чистом ядре. Он читает данные заново, объединяет предобработку и дерево в sklearn Pipeline, сохраняет его в `artifacts/model.pkl` и сверяет прогнозы до и после загрузки

## Пакетное обучение

Для одного запуска без Jupyter выполните `python train.py`. В Docker эту же работу выполняет сервис `train`. Команда `docker compose run --build --rm train` выведет метрики и положит `model.pkl` в именованный том `models`
