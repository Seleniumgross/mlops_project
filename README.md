# Прогноз цены аренды в Лондоне

Учебный проект по MLOps. По району, типу жилья и характеристикам объявления модель оценивает цену `price`. Одно наблюдение - объявление в дату выгрузки

Данные лежат в Yandex Object Storage в `s3://mlops26-course-bucket/prepared/listings.csv`. Для доступа скопируйте `.env.example` в `.env`. В `AWS_ACCESS_KEY_ID` запишите учебный `KEY_ID`, в `AWS_SECRET_ACCESS_KEY` - `ACCESS_KEY`. Адрес хранилища, регион, бакет и путь уже заполнены
